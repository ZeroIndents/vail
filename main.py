#!/usr/bin/env python3
"""Staircase lighting daemon, v3 (event-driven).

Loop: wake on a Frigate person event or every ``policy.loop_seconds``.
Each cycle:

1. refresh relay states and notice manual changes;
2. refresh sun/PV and measure the stair and entrance polygons;
3. estimate lights-off ambient per view and gate route requests;
4. reconcile Frigate occupancy and predictions with REST;
5. match each request to its destination and apply per-view timers;
6. decide (``controller``) and actuate (``relay``);
7. log training samples and decisions to ``data/ambient.db``; publish telemetry.

Usage:
    main.py [config.yaml] [--dry-run] [--once]

``--dry-run`` reads everything and logs what it would do, but never commands a relay
and publishes no MQTT telemetry. It can run alongside the live service as a shadow.
"""

import argparse
import fcntl
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

# Single-frame boosting inference otherwise spins up an OpenMP team on every event.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import traffic
import settings as settings_mod
from ambient_model import AmbientEstimator
from controller import OFF, ON, CameraLevel, Controller, Inputs
from light_meter import LightMeter, Reading
from presence import NEVER, PresenceTracker
from relay import Relay
from solar_anchor import SolarAnchor, SolarAnchorState
from view_requests import ViewRequests

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_EVERY = 60.0
DECISION_LOG_EVERY = 60.0
DECISION_RETENTION_DAYS = 14.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Service:
    def __init__(self, cfg: settings_mod.Settings, dry_run: bool = False):
        self.cfg = cfg
        self.dry_run = dry_run
        self.running = True
        self.status_file = Path(cfg.data_dir) / "controller-status.json"
        self.request_ids = {}
        self.restart_after = {}
        self.buffer_deadlines = {} if dry_run else self._saved_buffers()

        self.meter = LightMeter(cfg.frigate_url, cfg.frigate_timeout, cfg.snapshot_height)
        self.presence = PresenceTracker(
            {c.camera_id: c.zone for c in cfg.cameras.values()},
            views=cfg.cameras,
            routes=cfg.routes,
            entrance=cfg.entrance_camera,
            min_score=cfg.min_person_score,
            topic_prefix=cfg.frigate_prefix,
            frigate_url=cfg.frigate_url,
            timeout=cfg.frigate_timeout,
            reconcile_seconds=cfg.reconcile_seconds,
        )

        self.meters = dict(cfg.cameras)
        if cfg.entrance_camera and cfg.entrance_entity:
            self.meters[cfg.entrance_camera.camera_id] = cfg.entrance_camera
        self.requests = {view: ViewRequests() for view in self.meters}
        for view, oid in self.request_ids.items():
            if view in self.requests and self.buffer_deadlines.get(view, 0) > time.time():
                self.requests[view].admitted.add(oid)
        self.estimator = AmbientEstimator(
            {cam: c.initial_bulb_gain for cam, c in self.meters.items()},
            cfg.data_dir, cfg.quantile, cfg.max_mae,
            model_dir=os.path.join(cfg.data_dir, "ambient-gated"),
            cutoffs={cam: c.bright_threshold for cam, c in self.meters.items()},
        )
        controller_options = dict(
            evening_on_min=cfg.evening_on_min,
            morning_off_min=cfg.morning_off_min,
            occupancy_hold=cfg.occupancy_hold_seconds,
            event_policy=not (cfg.daytime_dark_occupancy or cfg.darkness_or_person_only),
            daytime_dark_occupancy=cfg.daytime_dark_occupancy,
            darkness_or_person_only=cfg.darkness_or_person_only,
            absolute_dark_sun_elevation=cfg.absolute_dark_sun_elevation,
            absolute_dark_sky_luma=cfg.absolute_dark_sky_luma,
            absolute_dark_ground_luma=cfg.absolute_dark_ground_luma,
            dark_dwell=cfg.dark_dwell_seconds,
            bright_dwell=cfg.bright_dwell_seconds,
            min_on=cfg.min_on_seconds,
            manual_override=cfg.manual_override_seconds,
            entrance_rule=cfg.entrance_rule,
        )
        self.controller = Controller(**controller_options)
        self.stairs = Relay(cfg.ha_url, cfg.ha_token, cfg.staircase_entity, cfg.staircase_name,
                            cfg.command_cooldown_seconds, cfg.verify_seconds)
        self.lower_cameras = list(cfg.staircase_lower_cameras or cfg.cameras.keys())
        self.upper_cameras = list(cfg.staircase_upper_cameras)
        self.stairs_upper = (
            Relay(cfg.ha_url, cfg.ha_token, cfg.staircase_upper_entity, cfg.staircase_upper_name,
                  cfg.command_cooldown_seconds, cfg.verify_seconds)
            if cfg.staircase_upper_entity else None
        )
        self.controller_upper = Controller(**controller_options) if self.stairs_upper else None
        self.camera_relays = {
            cam: [relay for relay, cameras in ((self.stairs, self.lower_cameras),
                                              (self.stairs_upper, self.upper_cameras))
                  if relay and cam in cameras]
            for cam in cfg.cameras
        }
        self.entrance_reading = None
        self.doorway_reading = None
        self.eligible_since = {}
        self._estimates = {}
        self.entrance = (
            Relay(cfg.ha_url, cfg.ha_token, cfg.entrance_entity, cfg.entrance_name,
                  cfg.command_cooldown_seconds, cfg.verify_seconds)
            if cfg.entrance_entity else None
        )
        self.entry_view = cfg.entrance_camera.camera_id if cfg.entrance_camera else None
        if self.entrance and self.entry_view:
            self.camera_relays[self.entry_view] = [self.entrance]
        self.controller_entry = Controller(**controller_options)
        self.solar_source = SolarAnchor(cfg.ha_url, cfg.ha_token, cfg.sun_entity, cfg.solar_entity)

        self.telemetry = None     # created in start()

        self.solar: Optional[SolarAnchorState] = None
        self.outdoor: Dict[str, Optional[float]] = {"sky_luma": None, "ground_luma": None}
        self.readings: Dict[str, Optional[Reading]] = {}
        self._solar_at = self._outdoor_at = self._read_at = self._refresh_at = 0.0
        self._sample_at: Dict[str, float] = {}
        self._last_log = self._last_decision_log = 0.0
        self._last_mode = ""
        self._last_upper_mode = None
        self._last_entrance_mode = None
        self._retrain_thread: Optional[threading.Thread] = None
        self._last_retrain_day = -1
        self.traffic_model = None
        self._report_at = 0
        self._report_worker = None

    def _saved_buffers(self):
        """Keep unexpired timers across a service restart without replaying tracks."""
        try:
            status = json.loads(self.status_file.read_text())
            saved = status["timestamp"]
            now = time.time()
            hold = self.cfg.occupancy_hold_seconds
            if status.get("dry_run") or not 0 <= now - saved < hold:
                return {}
            self.request_ids = status.get("request_ids", {})
            self.restart_after = {name: until for name, until in status.get("restart_after", {}).items()
                                  if now < until <= saved + self.cfg.command_cooldown_seconds + 1}
            return {view: saved + seconds
                    for view, seconds in status["view_buffer_seconds"].items()
                    if 0 < seconds <= hold}
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            return {}

    # ------------------------------------------------------------- sources

    def _refresh_solar(self, now: float) -> None:
        if now - self._solar_at < self.cfg.ha_poll_seconds and self.solar is not None:
            return
        self._solar_at = now
        self.solar = self.solar_source.get_state()

    def _refresh_outdoor(self, now: float) -> None:
        if not self.cfg.outdoor_camera or now - self._outdoor_at < self.cfg.sample_interval_seconds:
            return
        self._outdoor_at = now
        frame = self.meter.fetch(self.cfg.outdoor_camera)
        entry = self.cfg.entrance_camera
        if entry and entry.camera_id == self.cfg.outdoor_camera:
            self.entrance_reading = (self.meter.measure_frame(entry.camera_id, frame, entry.light_polygon)
                                     if frame is not None else None)
        if frame is None:
            self.outdoor = {"sky_luma": None, "ground_luma": None}
            return
        sky = self.meter.measure_frame(self.cfg.outdoor_camera + ":sky", frame, self.cfg.outdoor_sky)
        ground = self.meter.measure_frame(self.cfg.outdoor_camera + ":ground", frame,
                                          self.cfg.outdoor_ground)
        self.outdoor = {"sky_luma": sky.mean if sky else None,
                        "ground_luma": ground.mean if ground else None}

    def _refresh_light(self, now: float) -> None:
        if now - self._read_at < self.cfg.loop_seconds * 0.9:
            return                       # woken early by presence: reuse fresh readings
        self._read_at = now
        frames = {}
        for cam, c in self.cfg.cameras.items():
            if c.camera_id not in frames:
                frames[c.camera_id] = self.meter.fetch(c.camera_id)
            frame = frames[c.camera_id]
            self.readings[cam] = (self.meter.measure_frame(cam, frame, c.stair_polygon)
                                  if frame is not None else None)
            if c.doorway_polygon:
                self.doorway_reading = (self.meter.measure_frame(cam + ":door", frame, c.doorway_polygon)
                                        if frame is not None else None)
        entry = self.cfg.entrance_camera
        if entry and (entry.camera_id != self.cfg.outdoor_camera or self._outdoor_at != now):
            self.entrance_reading = self.meter.read(entry.camera_id, entry.light_polygon)

    def _ambient(self, cam, est, lit, sun):
        """Correct auto-exposure only while lamps affect this view."""
        cfg = self.cfg.cameras.get(cam)
        if not lit or not cfg:
            return
        if (cfg.doorway_polygon and self.doorway_reading
                and time.time() - self.doorway_reading.timestamp <= 4 * self.cfg.loop_seconds + 5):
            door = self.doorway_reading.luma
            if door < 0.18 and est.measured > 0.18 and (sun is None or sun < 5):
                # Bulbs illuminate the steps even before dawn.
                est.ambient, est.source = 0.0, "dark doorway"
            elif (door >= 0.40 and est.model_median is not None
                  and (est.model_median < cfg.bright_threshold)
                  == (est.ambient < cfg.bright_threshold)):
                # Correct backlighting only if the local estimate agrees on eligibility.
                est.ambient = min(est.measured, max(est.ambient, est.model_median))
                est.source = "doorway+model"

    def _conditions(self) -> Dict[str, Optional[float]]:
        s = self.solar
        ok = bool(s and s.data_available)
        return {
            "sun_elevation": s.sun_elevation if ok else None,
            "sun_azimuth": s.sun_azimuth if ok else None,
            "pv_watts": s.pv_watts if ok else None,
            "sky_luma": self.outdoor.get("sky_luma"),
            "ground_luma": self.outdoor.get("ground_luma"),
        }

    def _refresh_relays(self, now: float) -> None:
        pending = any(r and r._pending is not None
                      for r in (self.stairs, self.stairs_upper, self.entrance))
        interval = (self.cfg.loop_seconds if (self.dry_run or pending)
                    else self.cfg.state_refresh_seconds)
        if now - self._refresh_at < interval:
            return
        previous_refresh, self._refresh_at = self._refresh_at, now
        before = self.stairs.state
        state = self.stairs.refresh()
        if self.stairs_upper is not None:
            before_upper = self.stairs_upper.state
            state_upper = self.stairs_upper.refresh()
            if before_upper in (ON, OFF) and state_upper in (ON, OFF) and state_upper != before_upper:
                self.estimator.transition(now, state_upper == ON, learn=self.dry_run,
                                          cameras=self.upper_cameras)
                self.estimator.store.mark_near_transition(previous_refresh - 1.0, now, self.upper_cameras)
                log(f"upper relay changed externally: {before_upper} -> {state_upper}")
        if self.entrance is not None:
            before_entry = self.entrance.state
            state_entry = self.entrance.refresh()
            if (self.entry_view and before_entry in (ON, OFF) and state_entry in (ON, OFF)
                    and before_entry != state_entry):
                self.estimator.transition(now, state_entry == ON, learn=self.dry_run,
                                          cameras=[self.entry_view])
                self.estimator.store.mark_near_transition(previous_refresh - 1.0, now, [self.entry_view])
        if before in (ON, OFF) and state in (ON, OFF) and state != before:
            # Changed outside this daemon. In dry-run that is the live service acting,
            # polled every loop, so its timing is good enough to learn the bulb gain.
            self.estimator.transition(now, state == ON, learn=self.dry_run,
                                      cameras=self.lower_cameras)
            # Samples logged since the previous poll may already show the new state.
            self.estimator.store.mark_near_transition(previous_refresh - 1.0, now, self.lower_cameras)
            log(f"relay changed externally: {before} -> {state}")

    # --------------------------------------------------------------- cycle

    def cycle(self, *, refresh_sources: bool = True) -> dict:
        started = now = time.time()
        if refresh_sources:
            self._refresh_relays(now)
            self._refresh_solar(now)
            self._refresh_outdoor(now)
            self._refresh_light(now)

        conditions = self._conditions()
        # Evaluate the clock after source I/O, including slow camera timeouts.
        now = time.time()
        levels: Dict[str, CameraLevel] = {}
        estimates = {}
        fresh_until = {}
        samples = {}
        for cam, c in self.meters.items():
            reading = self.entrance_reading if cam == self.entry_view else self.readings.get(cam)
            if reading is not None:
                fresh_until[cam] = reading.timestamp + 4 * self.cfg.loop_seconds + 5
            if (reading is None or fresh_until[cam] < now or not 0 <= reading.luma <= 1
                    or any(r.state not in (ON, OFF) or r.last_error for r in self.camera_relays[cam])):
                levels[cam] = CameraLevel.from_config(None, c)
                continue
            relay_on = any(r.state == ON for r in self.camera_relays[cam])
            # An event can wake us again before the camera shows a new relay
            # state. Never apply a new bulb gain to an old or settling frame.
            previous = self._estimates.get(cam)
            settling = any(reading.timestamp < r.last_command_at + 2
                           for r in self.camera_relays[cam])
            if previous and (previous[0] == reading.timestamp or
                             (settling and reading.timestamp - previous[0] <= 4)):
                est = previous[1]
            else:
                est = self.estimator.estimate(cam, reading.timestamp, reading.luma, relay_on, conditions)
                self._ambient(cam, est, relay_on, conditions["sun_elevation"])
                self._estimates[cam] = (reading.timestamp, est)
            samples[cam] = self._estimates[cam][0]
            estimates[cam] = est
            levels[cam] = CameraLevel.from_config(est.ambient, c)
            if refresh_sources:
                self._log_sample(cam, now, reading, relay_on, conditions)

        def update_targets(at):
            for view, lv in levels.items():
                if fresh_until.get(view, 0) < at:
                    lv.ambient = None
            self.presence.set_tracking_targets(
                {view: fresh_until[view] for view, lv in levels.items() if lv.level != "NONE"},
                {view for view, lv in levels.items() if lv.eligible}, at)

        update_targets(time.time())
        if refresh_sources:
            self.presence.poll_rest(fallback_interval=self.cfg.loop_seconds)
            now = time.time()
            update_targets(now)  # an HTTP timeout can invalidate a frame

        snap = self.presence.snapshot(consume_detections=True)
        now = time.time()
        hold = self.cfg.occupancy_hold_seconds
        predictions = {target: event for target, event in snap.predictions.items()
                       if levels[target].eligible and 0 <= now - event["at"] < hold}
        for view, lv in levels.items():
            if lv.eligible:
                self.eligible_since.setdefault(view, now)
            else:
                self.eligible_since.pop(view, None)

        # Match the event and the brightness in the same area before combining
        # requests for a shared relay. A forecourt arrival can also pre-light
        # the ground steps, subject to the ground steps' own meter.
        view_buffers = {}

        accepted = {}
        command_events = {}

        def circuit_activity(name, views):
            occupied, age, forecast, remaining = False, NEVER, None, 0
            best = (False, 0)
            for view in views:
                sources = [view]
                if (view in self.lower_cameras and self.cfg.cameras[view].doorway_polygon
                        and self.entry_view):
                    sources.append(self.entry_view)

                if not self.controller.event_policy:
                    occupied |= any(source in snap.views_now for source in sources)
                    age = min(age, *(snap.seconds_by_view.get(source, NEVER) for source in sources))
                    continue
                event = predictions.get(view)
                present, deadline, owner = self.requests[view].update(
                    snapshot=snap, sources=sources, eligible_since=self.eligible_since.get(view),
                    sample=samples.get(view), now=now, hold=hold,
                    relay_off=all(r.reliable_state == OFF for r in self.camera_relays[view]),
                    deadline=self.buffer_deadlines.get(view, 0), owner=self.request_ids.get(view),
                    prediction=event)
                # If an arrival was shorter than the minimum-off interval,
                # don't start a 120-second buffer on an already empty flight.
                if name in self.restart_after and not present and not event:
                    deadline = 0
                occupied |= present
                if event and (not forecast or event["at"] > forecast["at"]):
                    forecast = event
                # Prioritise a live qualifying person over a simultaneous
                # exit or prediction on a sibling view of this circuit.
                if (present, deadline) > best:
                    best = (present, deadline)
                    command_events[name] = owner
                    if deadline > now:
                        accepted[name] = view
                if deadline > now:
                    self.buffer_deadlines[view] = deadline
                    self.request_ids[view] = owner
                    left = deadline - now
                    remaining = max(remaining, left)
                    if present or not event or deadline > event["at"] + hold:
                        age = min(age, max(0, hold - left))
                    view_buffers[view] = round(left, 1)
                else:
                    self.buffer_deadlines.pop(view, None)
                    self.request_ids.pop(view, None)
            return occupied, age, forecast, round(remaining, 1)

        solar_ok = bool(self.solar and self.solar.data_available)
        checked = time.time()
        detection_live = (snap.reason in ("frigate-websocket + REST", "mqtt")
                          and checked - started < 10 and not self.stairs.last_error
                          and self.stairs.state in (ON, OFF)
                          and all(self.meter.detection_live(cam, checked) for cam in self.presence.cameras))

        lower_levels = {c: levels[c] for c in self.lower_cameras}
        lower_occupied, lower_since, lower_prediction, lower_buffer = circuit_activity("lower", self.lower_cameras)
        upper_occupied, upper_since, upper_prediction, upper_buffer = circuit_activity("upper", self.upper_cameras)
        exterior = self.entrance_reading
        interior = self.doorway_reading

        decision = self.controller.decide(Inputs(
            detection_live=detection_live,
            sky_luma=conditions["sky_luma"],
            ground_luma=conditions["ground_luma"],
            now=now,
            cameras=lower_levels,
            presence_known=snap.known,
            occupied_now=lower_occupied,
            prediction=lower_prediction,
            seconds_since_person=lower_since,
            accepted_view=accepted.get("lower"),
            restart_after=self.restart_after.get("lower", 0),
            relay_state=self.stairs.reliable_state,
            sun_elevation=self.solar.sun_elevation if solar_ok else None,
            manual_change_at=None if self.dry_run else self.stairs.manual_change_at,
        ))
        probability, extend = traffic.assess(self.traffic_model, now, lower_since)
        if (not self.controller.event_policy and extend and self.stairs.state == ON
                and decision.desired == OFF and decision.mode == "VACANT"
                and not lower_occupied and snap.known and detection_live):
            decision.desired = ON
            decision.mode = "TRAFFIC_HOLD"
            decision.reason = "Likely return within 30 seconds of vacancy timeout"

        upper_decision = None
        upper_cmd = None
        if self.stairs_upper is not None and self.controller_upper is not None:
            upper_levels = {c: levels[c] for c in self.upper_cameras}
            upper_decision = self.controller_upper.decide(Inputs(
                detection_live=detection_live,
                sky_luma=conditions["sky_luma"],
                ground_luma=conditions["ground_luma"],
                now=now,
                cameras=upper_levels,
                presence_known=snap.known,
                occupied_now=upper_occupied,
                seconds_since_person=upper_since,
                prediction=upper_prediction,
                accepted_view=accepted.get("upper"),
                restart_after=self.restart_after.get("upper", 0),
                relay_state=self.stairs_upper.reliable_state,
                sun_elevation=self.solar.sun_elevation if solar_ok else None,
                manual_change_at=None if self.dry_run else self.stairs_upper.manual_change_at,
            ))
            upper_cmd = self._actuate(
                self.stairs_upper, upper_decision.desired, now, learn=True,
                occupied=upper_occupied and upper_decision.mode == "OCCUPANCY",
                cameras=self.upper_cameras,
            )

        decided_at = time.time()

        command = self._actuate(
            self.stairs, decision.desired, now, learn=True,
            occupied=lower_occupied and decision.mode == "OCCUPANCY",
            cameras=self.lower_cameras,
        )
        command_finished_at = time.time() if command else None
        entrance_desired = decision.entrance_desired
        entrance_cmd = entry_decision = None
        entry_buffer = 0
        if self.entrance is not None:
            if (self.controller.event_policy and self.entry_view
                    and self.cfg.entrance_rule == "ambient_person"):
                occupied, since, _, entry_buffer = circuit_activity("entrance", [self.entry_view])
                entry_decision = self.controller_entry.decide(Inputs(
                    now=now, cameras={self.entry_view: levels[self.entry_view]},
                    presence_known=snap.known, occupied_now=occupied,
                    seconds_since_person=since, accepted_view=accepted.get("entrance"),
                    restart_after=self.restart_after.get("entrance", 0),
                    relay_state=self.entrance.reliable_state))
                entrance_desired = entry_decision.desired
            entrance_cmd = self._actuate(self.entrance, entrance_desired, now,
                                         learn=bool(self.entry_view), cameras=[self.entry_view])

        for name, cmd in (("lower", command), ("upper", upper_cmd), ("entrance", entrance_cmd)):
            if cmd == "turned off" and self.cfg.command_cooldown_seconds > 0:
                self.restart_after[name] = time.time() + self.cfg.command_cooldown_seconds
            elif self.restart_after.get(name, 0) <= now or cmd == "turned on":
                self.restart_after.pop(name, None)

        payload = self._payload(now, decision, snap, estimates, command, entrance_cmd)
        payload["entrance_desired"] = entrance_desired
        if entry_decision:
            payload.update(entrance_mode=entry_decision.mode, entrance_reason=entry_decision.reason)
        if upper_decision is not None and self.stairs_upper is not None:
            payload.update({
                "upper_mode": upper_decision.mode,
                "upper_reason": upper_decision.reason,
                "upper_desired": upper_decision.desired,
                "upper_relay": self.stairs_upper.state,
                "upper_command": upper_cmd,
            })
        payload.update({
            "levels": {cam: lv.level for cam, lv in levels.items()},
            "entrance_luma": exterior.luma if exterior else None,
            "doorway_luma": interior.luma if interior else None,
            "eligible_views": sorted(self.eligible_since),
            "predictions": predictions,
            "person_buffer_seconds": {"lower": lower_buffer, "upper": upper_buffer,
                                      "entrance": entry_buffer},
            "view_buffer_seconds": view_buffers,
            "accepted_views": accepted,
            "request_ids": dict(self.request_ids),
            "restart_after": dict(self.restart_after),
            "command_events": {
                name: command_events[name]
                for name, cmd in (("lower", command), ("upper", upper_cmd), ("entrance", entrance_cmd))
                if cmd and not decision.is_night and command_events.get(name)
            },
            "detection_live": detection_live,
            "decided_at": decided_at,
            "return_probability_30s": probability,
            "traffic_validated": bool(self.traffic_model and self.traffic_model["validated"]),
            "detections": snap.detections,
            "command_started_at": self.stairs.last_command_at if command and not self.dry_run else None,
            "command_finished_at": command_finished_at,
            "upper_command_started_at": self.stairs_upper.last_command_at
            if upper_cmd and self.stairs_upper is not None and not self.dry_run else None,
            "entrance_command_started_at": self.entrance.last_command_at
            if entrance_cmd and not self.dry_run else None,
        })
        for name, prefix in (("lower", ""), ("upper", "upper_"), ("entrance", "entrance_")):
            if payload.get(prefix + "command") != "turned off":
                continue
            if {"lower": self._last_mode, "upper": self._last_upper_mode,
                    "entrance": self._last_entrance_mode}[name] == "NIGHT":
                payload[prefix + "reason"] = "Overnight schedule ended. " + payload[prefix + "reason"]
                payload["command_events"].pop(name, None)
            elif name in command_events:
                payload[prefix + "reason"] = f"No active person or route. {hold:g}s hold expired"
        decision.reason = payload["reason"]
        self._log(now, decision, snap, estimates, command, payload)
        if not self.dry_run:
            self._write_status(payload)
        if self.telemetry is not None:
            self.telemetry.publish(payload)
        self._maybe_retrain(now)
        if not self.dry_run and now >= self._report_at and (
                not self._report_worker or not self._report_worker.is_alive()):
            self._report_at = now + 900
            def update_reports():
                try:
                    self.traffic_model = traffic.refresh(self.cfg, log)
                except Exception as exc:
                    log("Traffic model update failed " + type(exc).__name__)
            self._report_worker = threading.Thread(target=update_reports, daemon=True)
            self._report_worker.start()
        return payload

    def _write_status(self, payload: dict) -> None:
        pending = self.status_file.with_suffix(".tmp")
        try:
            pending.write_text(json.dumps(payload), encoding="utf-8")
            pending.replace(self.status_file)
        except OSError:
            pass  # A diagnostics write failure must not stop light control.

    def _actuate(self, relay: Relay, desired: str, now: float, learn: bool,
                 occupied: bool = False, cameras: Optional[list] = None) -> Optional[str]:
        if desired not in (ON, OFF) or desired == relay.state:
            return None
        # Never attempt a blind OFF, even for legacy policies. The clock
        # may still request overnight ON when the state is unknown.
        if desired == OFF and relay.reliable_state != ON:
            return None
        immediate = (occupied or self.controller.event_policy
                     or self.controller.is_night(now, None))
        if relay.in_cooldown() and (not immediate or relay.last_error or relay.fault):
            return None
        if self.dry_run:
            return f"would turn {desired}"
        if relay.command(desired):
            if learn:
                self.estimator.transition(now, desired == ON, learn=True, cameras=cameras)
            return f"turned {desired}"
        return f"FAILED to turn {desired}: {relay.last_error}"

    def _log_sample(self, cam: str, now: float, reading: Reading, relay_on: bool, conditions) -> None:
        if not self.camera_relays[cam] or any(
                r.state not in (ON, OFF) or r._pending is not None or r.last_error
                for r in self.camera_relays[cam]):
            return                    # relay state not trustworthy: not a clean label
        if now - self._sample_at.get(cam, 0.0) < self.cfg.sample_interval_seconds:
            return
        self._sample_at[cam] = now
        self.estimator.store.add_sample(reading.timestamp, cam, reading.luma, relay_on,
                                        self.estimator.near_transition(reading.timestamp, cam), conditions)

    def _payload(self, now, decision, snap, estimates, command, entrance_cmd) -> dict:
        from settings import slug
        payload = {
            "timestamp": now,
            "mode": decision.mode,
            "reason": decision.reason,
            "desired": decision.desired,
            "relay": self.stairs.state,
            "command": command,
            "entrance_desired": decision.entrance_desired,
            "entrance_relay": self.entrance.state if self.entrance else None,
            "entrance_command": entrance_cmd,
            "is_night": decision.is_night,
            "levels": decision.levels,
            "presence_known": snap.known,
            "presence_source": snap.reason,
            "occupied_now": snap.occupied_now,
            "seconds_since_person": None if snap.seconds_since_last == NEVER
            else round(snap.seconds_since_last, 1),
            "person_cameras": snap.cameras_now,
            "person_views": snap.views_now,
            "sun_elevation": self.solar.sun_elevation if self.solar else None,
            "pv_watts": self.solar.pv_watts if self.solar else None,
            "outdoor": self.outdoor,
            "fault": "; ".join(f for f in (self.stairs.fault,
                                           self.stairs_upper.fault if self.stairs_upper else "",
                                           self.entrance.fault if self.entrance else "") if f),
            "camera_errors": dict(self.meter.last_error),
            "dry_run": self.dry_run,
        }
        info = self.estimator.info()
        for cam in self.meters:
            s = slug(cam)
            est = estimates.get(cam)
            payload[f"luma_{s}"] = round(est.measured, 4) if est else None
            payload[f"ambient_{s}"] = est.ambient if est else None
            payload[f"ambient_source_{s}"] = est.source if est else None
            payload[f"model_mae_{s}"] = info[cam]["model"].get("holdout_mae")
        return payload

    def _log(self, now, decision, snap, estimates, command, payload) -> None:
        changed = (decision.mode != self._last_mode
                   or payload.get("upper_mode") != self._last_upper_mode
                   or payload.get("entrance_mode") != self._last_entrance_mode
                   or payload.get("upper_command") is not None
                   or command is not None or payload["entrance_command"] is not None
                   or bool(snap.detections))
        if changed or now - self._last_log >= LOG_EVERY:
            self._last_log = now
            amb = " ".join(
                f"{cam}={e.ambient:.3f}{'*' if e.source != 'measured' else ''}"
                for cam, e in estimates.items()
            ) or "no-camera"
            if not snap.known:
                person = "BLIND"
            elif snap.occupied_now:
                person = "now:" + ",".join(snap.cameras_now)
            elif snap.seconds_since_last != NEVER:
                person = f"{snap.seconds_since_last:.0f}s ago"
            else:
                person = "none"
            log(f"[{decision.mode}] stairs={self.stairs.state}->{decision.desired}"
                f"{' (' + command + ')' if command else ''} | ambient {amb} | person {person}"
                f" via {snap.reason or 'n/a'} | {decision.reason}")
        if changed or now - self._last_decision_log >= DECISION_LOG_EVERY:
            self._last_decision_log = now
            self.estimator.store.add_decision(
                now, decision.mode, decision.desired, self.stairs.state, command, decision.reason,
                snap.known, snap.occupied_now,
                None if snap.seconds_since_last == NEVER else snap.seconds_since_last, payload)
        self._last_mode = decision.mode
        self._last_upper_mode = payload.get("upper_mode")
        self._last_entrance_mode = payload.get("entrance_mode")

    # -------------------------------------------------------------- retrain

    def _maybe_retrain(self, now: float) -> None:
        lt = time.localtime(now)
        if lt.tm_hour != self.cfg.retrain_hour or lt.tm_yday == self._last_retrain_day:
            return
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return
        self._last_retrain_day = lt.tm_yday

        def work() -> None:
            try:
                now_ts = time.time()
                self.estimator.store.prune(now_ts - self.cfg.retention_days * 86400,
                                           now_ts - DECISION_RETENTION_DAYS * 86400)
                result = self.estimator.retrain(self.cfg.retention_days, self.cfg.min_training_samples)
                log(f"retrain: {result}")
            except Exception as exc:
                log(f"retrain failed: {exc}")

        self._retrain_thread = threading.Thread(target=work, name="retrain", daemon=True)
        self._retrain_thread.start()

    # ----------------------------------------------------------------- run

    def run(self) -> None:
        log(f"starting ({'DRY RUN' if self.dry_run else 'LIVE'}) with cameras "
            f"{', '.join(self.cfg.cameras)}")
        self.start()
        next_refresh = time.monotonic()
        while self.running:
            started = time.monotonic()
            refresh_sources = started >= next_refresh
            if refresh_sources:
                next_refresh = started + self.cfg.loop_seconds
            self.presence.wake.clear()      # the cycle sees every change made before this
            try:
                self.cycle(refresh_sources=refresh_sources)
            except Exception as exc:  # one bad cycle must not kill the daemon
                log(f"cycle error: {exc!r}")
            remaining = max(0.0, next_refresh - time.monotonic())
            # Re-evaluate at the end of a minimum-off interval even when
            # that falls between regular camera refreshes.
            now = time.time()
            for until in self.restart_after.values():
                if until > now:
                    remaining = min(remaining, until - now)
            self.presence.wake.wait(timeout=remaining)

    def start(self) -> None:
        cfg = self.cfg
        if not cfg.mqtt_enabled:
            log("Presence from Frigate WebSocket with REST fallback")
            self.presence.start_websocket()
            return
        self.presence.start(cfg.mqtt_broker, cfg.mqtt_port, cfg.mqtt_username, cfg.mqtt_password)
        if not self.dry_run:
            from telemetry import Telemetry
            self.telemetry = Telemetry(cfg.mqtt_broker, cfg.mqtt_port, cfg.mqtt_username,
                                       cfg.mqtt_password, cfg.discovery_prefix, cfg.state_prefix,
                                       {cam: getattr(c, "name", cfg.entrance_name)
                                        for cam, c in self.meters.items()})

    def shutdown(self) -> None:
        self.running = False
        self.presence.wake.set()
        self.presence.stop()
        if self.telemetry is not None:
            self.telemetry.stop()
        if self._retrain_thread is not None:
            self._retrain_thread.join(timeout=30)
        self.estimator.store.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", nargs="?", default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="never command relays")
    parser.add_argument("--once", action="store_true", help="run one cycle, print it, exit")
    args = parser.parse_args(argv)

    cfg = settings_mod.load(args.config)
    # The kernel releases the lock on exit, including a crash or systemd restart.
    if not (args.dry_run or args.once):
        Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
        lock = (Path(cfg.data_dir) / "controller.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a live controller already owns this data directory")
    service = Service(cfg, dry_run=args.dry_run or args.once)

    if args.once:
        import json
        service.start()
        time.sleep(2.0)                      # let MQTT connect and retained topics arrive
        print(json.dumps(service.cycle(), indent=2, default=str))
        print(json.dumps(service.estimator.info(), indent=2, default=str))
        service.shutdown()
        return 0

    def stop(signum, frame):
        # Only flip a flag: logging or Event.set() here can deadlock on locks held by
        # the interrupted main thread. The loop notices within loop_seconds.
        service.running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        service.run()
    finally:
        service.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
