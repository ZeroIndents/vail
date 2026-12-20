#!/usr/bin/env python3
"""Staircase lighting daemon, v3 (event-driven).

Loop: wake on a Frigate person event or every ``policy.loop_seconds``.
Each cycle:

1. refresh sun/PV (every ``home_assistant.poll_seconds``) and the outdoor camera;
2. read the masked stair luma of each camera (at most once per loop period);
3. poll Frigate's REST events (reconcile, or fallback when MQTT is not delivering);
4. refresh the relay state from HA and notice manual changes;
5. estimate lights-off ambient per camera (``ambient_model``);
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
from controller import KEEP, OFF, ON, CameraLevel, Controller, Inputs
from light_meter import LightMeter, Reading
from presence import NEVER, PresenceTracker
from relay import Relay
from solar_anchor import SolarAnchor, SolarAnchorState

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

        self.meter = LightMeter(cfg.frigate_url, cfg.frigate_timeout, cfg.snapshot_height)
        self.presence = PresenceTracker(
            {cam: c.zone for cam, c in cfg.cameras.items()},
            min_score=cfg.min_person_score,
            topic_prefix=cfg.frigate_prefix,
            frigate_url=cfg.frigate_url,
            timeout=cfg.frigate_timeout,
            reconcile_seconds=cfg.reconcile_seconds,
        )

        self.estimator = AmbientEstimator(
            {cam: c.initial_bulb_gain for cam, c in cfg.cameras.items()},
            cfg.data_dir, cfg.quantile, cfg.max_mae,
        )
        self.controller = Controller(
            evening_on_min=cfg.evening_on_min,
            morning_off_min=cfg.morning_off_min,
            occupancy_hold=cfg.occupancy_hold_seconds,
            daytime_dark_occupancy=cfg.daytime_dark_occupancy,
            dark_dwell=cfg.dark_dwell_seconds,
            bright_dwell=cfg.bright_dwell_seconds,
            min_on=cfg.min_on_seconds,
            manual_override=cfg.manual_override_seconds,
            entrance_rule=cfg.entrance_rule,
        )
        self.stairs = Relay(cfg.ha_url, cfg.ha_token, cfg.staircase_entity, cfg.staircase_name,
                            cfg.command_cooldown_seconds, cfg.verify_seconds)
        self.entrance = (
            Relay(cfg.ha_url, cfg.ha_token, cfg.entrance_entity, cfg.entrance_name,
                  cfg.command_cooldown_seconds, cfg.verify_seconds)
            if cfg.entrance_entity else None
        )
        self.solar_source = SolarAnchor(cfg.ha_url, cfg.ha_token, cfg.sun_entity, cfg.solar_entity)

        self.telemetry = None     # created in start()

        self.solar: Optional[SolarAnchorState] = None
        self.outdoor: Dict[str, Optional[float]] = {"sky_luma": None, "ground_luma": None}
        self.readings: Dict[str, Optional[Reading]] = {}
        self._solar_at = self._outdoor_at = self._read_at = self._refresh_at = 0.0
        self._sample_at: Dict[str, float] = {}
        self._last_log = self._last_decision_log = 0.0
        self._last_mode = ""
        self._retrain_thread: Optional[threading.Thread] = None
        self._last_retrain_day = -1
        self.traffic_model = None
        self._report_at = 0
        self._report_worker = None
        self._last_relay_state = "unknown"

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
        for cam, c in self.cfg.cameras.items():
            self.readings[cam] = self.meter.read(cam, c.stair_polygon)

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
        pending = self.stairs._pending is not None
        interval = (self.cfg.loop_seconds if (self.dry_run or pending)
                    else self.cfg.state_refresh_seconds)
        if now - self._refresh_at < interval:
            return
        previous_refresh, self._refresh_at = self._refresh_at, now
        before = self.stairs.state
        state = self.stairs.refresh()
        if self.entrance is not None:
            self.entrance.refresh()
        if before in (ON, OFF) and state in (ON, OFF) and state != before:
            # Changed outside this daemon. In dry-run that is the live service acting,
            # polled every loop, so its timing is good enough to learn the bulb gain.
            self.estimator.transition(now, state == ON, learn=self.dry_run)
            # Samples logged since the previous poll may already show the new state.
            self.estimator.store.mark_near_transition(previous_refresh - 1.0, now)
            log(f"relay changed externally: {before} -> {state}")

    # --------------------------------------------------------------- cycle

    def cycle(self, *, refresh_sources: bool = True) -> dict:
        now = time.time()
        if refresh_sources:
            self._refresh_solar(now)
            self._refresh_outdoor(now)
            self._refresh_light(now)
            self.presence.poll_rest(fallback_interval=self.cfg.loop_seconds)
            self._refresh_relays(now)

        conditions = self._conditions()
        relay_on = self.stairs.state == ON
        levels: Dict[str, CameraLevel] = {}
        estimates = {}
        for cam, c in self.cfg.cameras.items():
            reading = self.readings.get(cam)
            if reading is None or now - reading.timestamp > 4 * self.cfg.loop_seconds + 5:
                levels[cam] = CameraLevel(None, c.dark_threshold, c.bright_threshold)
                continue
            est = self.estimator.estimate(cam, reading.timestamp, reading.luma, relay_on, conditions)
            estimates[cam] = est
            levels[cam] = CameraLevel(est.ambient, c.dark_threshold, c.bright_threshold)
            if refresh_sources:
                self._log_sample(cam, now, reading, relay_on, conditions)

        snap = self.presence.snapshot(consume_detections=True)
        solar_ok = bool(self.solar and self.solar.data_available)
        checked = time.time()
        detection_live = (snap.reason in ("frigate-websocket + REST", "mqtt")
                          and checked - now < 10 and not self.stairs.last_error
                          and self.stairs.state in (ON, OFF)
                          and all(self.meter.detection_live(cam, checked) for cam in levels))
        decision = self.controller.decide(Inputs(
            detection_live=detection_live,
            sky_luma=conditions["sky_luma"],
            ground_luma=conditions["ground_luma"],
            now=now,
            cameras=levels,
            presence_known=snap.known,
            occupied_now=snap.occupied_now,
            seconds_since_person=snap.seconds_since_last,
            relay_state=self.stairs.state,
            sun_elevation=self.solar.sun_elevation if solar_ok else None,
            manual_change_at=None if self.dry_run else self.stairs.manual_change_at,
        ))
        probability, extend = traffic.assess(self.traffic_model, now, snap.seconds_since_last)
        if (extend and relay_on and decision.desired == OFF and decision.mode == "VACANT"
                and not snap.occupied_now and snap.known and detection_live):
            decision.desired = ON
            decision.mode = "TRAFFIC_HOLD"
            decision.reason = "Likely return within 30 seconds of vacancy timeout"
        decided_at = time.time()

        command = self._actuate(
            self.stairs, decision.desired, now, learn=True,
            occupied=snap.occupied_now and decision.mode == "OCCUPANCY",
        )
        command_finished_at = time.time() if command else None
        entrance_cmd = None
        if self.entrance is not None and not self.entrance.manual_active(
                self.cfg.manual_override_seconds):
            entrance_cmd = self._actuate(self.entrance, decision.entrance_desired, now, learn=False)

        payload = self._payload(now, decision, snap, estimates, command, entrance_cmd)
        payload.update({
            "detection_live": detection_live,
            "decided_at": decided_at,
            "return_probability_30s": probability,
            "traffic_validated": bool(self.traffic_model and self.traffic_model["validated"]),
            "detections": snap.detections,
            "command_started_at": self.stairs.last_command_at if command and not self.dry_run else None,
            "command_finished_at": command_finished_at,
            "entrance_command_started_at": self.entrance.last_command_at
            if entrance_cmd and not self.dry_run else None,
        })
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
                 occupied: bool = False) -> Optional[str]:
        if desired not in (ON, OFF) or desired == relay.state:
            return None
        # A fresh arrival can reverse a successful OFF immediately. Failed ON
        # attempts still back off and the controller still respects manual override.
        reverse_off = occupied and desired == ON and relay.expected == OFF and not relay.last_error
        if relay.in_cooldown() and not reverse_off:
            return None
        if self.dry_run:
            return f"would turn {desired}"
        if relay.command(desired):
            if learn:
                self.estimator.transition(now, desired == ON, learn=True)
            return f"turned {desired}"
        return f"FAILED to turn {desired}: {relay.last_error}"

    def _log_sample(self, cam: str, now: float, reading: Reading, relay_on: bool, conditions) -> None:
        if self.stairs.state not in (ON, OFF) or self.stairs._pending is not None:
            return                    # relay state not trustworthy: not a clean label
        if now - self._sample_at.get(cam, 0.0) < self.cfg.sample_interval_seconds:
            return
        self._sample_at[cam] = now
        self.estimator.store.add_sample(reading.timestamp, cam, reading.luma, relay_on,
                                        self.estimator.near_transition(now), conditions)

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
            "sun_elevation": self.solar.sun_elevation if self.solar else None,
            "pv_watts": self.solar.pv_watts if self.solar else None,
            "outdoor": self.outdoor,
            "fault": "; ".join(f for f in (self.stairs.fault,
                                           self.entrance.fault if self.entrance else "") if f),
            "camera_errors": dict(self.meter.last_error),
            "dry_run": self.dry_run,
        }
        info = self.estimator.info()
        for cam in self.cfg.cameras:
            s = slug(cam)
            est = estimates.get(cam)
            payload[f"luma_{s}"] = round(est.measured, 4) if est else None
            payload[f"ambient_{s}"] = round(est.ambient, 4) if est else None
            payload[f"ambient_source_{s}"] = est.source if est else None
            payload[f"model_mae_{s}"] = info[cam]["model"].get("holdout_mae")
        return payload

    def _log(self, now, decision, snap, estimates, command, payload) -> None:
        changed = (decision.mode != self._last_mode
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
            # Act on an arrival before waiting for another round of camera requests.
            if (refresh_sources and self.stairs.state == OFF and self.readings
                    and self.presence.snapshot().occupied_now and self._last_mode == "VACANT"):
                refresh_sources = False
                next_refresh = started
            try:
                self.cycle(refresh_sources=refresh_sources)
            except Exception as exc:  # one bad cycle must not kill the daemon
                log(f"cycle error: {exc!r}")
            remaining = max(0.0, next_refresh - time.monotonic())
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
                                       {cam: c.name for cam, c in cfg.cameras.items()})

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
