#!/usr/bin/env python3
"""Multi-camera adaptive staircase lighting daemon.

One 1 Hz cycle:

1. read sun/PV (``solar_anchor``) and the outdoor reference camera
2. measure all enabled staircase cameras (``camera_reader`` + ``light_index_engine``)
3. build the per-camera feature vector, predict BRIGHT/DIM/DARK (``ml_classifier``),
   and log the sample for later training
4. aggregate person presence across cameras (``person_tracker``)
5. evaluate the two-switch policy and actuate (``safety_envelope``)
6. publish MQTT telemetry and service manual corrections over HTTP

Failure policy: if no staircase camera yields a frame the policy is skipped entirely, so
a camera/Frigate outage never turns the lights off. Partial camera loss still evaluates
with the remaining cameras (2-of-N consensus adjusts accordingly).
"""

import json
import math
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional

import yaml

from camera_reader import CameraReader
from correction_server import CorrectionServer
from light_index_engine import LightIndexEngine
from ml_classifier import DarknessClassifier
from mqtt_publisher import MQTTPublisher, slug
from outdoor_reference import OutdoorReference
from person_tracker import PersonTracker
from safety_envelope import SafetyEnvelope
from solar_anchor import SolarAnchor

CALIBRATION_DIR = "data/calibration"


class LightsAndCameraService:
    def __init__(self, config_path: str):
        with open(config_path, "r") as handle:
            self.config = yaml.safe_load(handle) or {}

        self.running = True
        self._state_lock = threading.Lock()
        self.last_cycle: Dict[str, Any] = {}
        self._last_prune = 0.0
        self._last_loop_log = 0.0
        self._last_state_refresh = 0.0
        self._last_mqtt_attempt = 0.0
        self._mqtt_was_connected = False
        self._last_sample_log = 0.0
        self._retrain_thread: Optional[threading.Thread] = None

        signal.signal(signal.SIGINT, self._handle_exit)
        signal.signal(signal.SIGTERM, self._handle_exit)

        frigate_cfg = self.config.get("frigate", {})
        ha_cfg = self.config.get("home_assistant", {})
        engine_cfg = self.config.get("engine", {})
        ml_cfg = self.config.get("ml", {})
        sched_cfg = self.config.get("schedule", {})
        # 1 Hz logging is 260k rows/day/camera; a 5 s cadence keeps the training table
        # and its scans small without losing diurnal coverage.
        self.sample_interval_seconds = float(ml_cfg.get("sample_interval_seconds", 5.0))

        # ---------------------------------------------------------- data sources
        self.camera_reader = CameraReader(
            frigate_api_url=frigate_cfg.get("api_url", "http://127.0.0.1:5000"),
            timeout=frigate_cfg.get("timeout_seconds", 1.5),
            cache_seconds=frigate_cfg.get("snapshot_cache_seconds", 0.75),
        )
        self.solar_anchor = SolarAnchor(
            hass_url=ha_cfg.get("url", "http://demo.invalid:8123"),
            hass_token=ha_cfg.get("token", ""),
            sun_entity=ha_cfg.get("sun_entity", "sun.sun"),
            solar_entity=ha_cfg.get("solar_entity", "sensor.production"),
            night_solar_threshold=engine_cfg.get("night_solar_threshold_watts", 20.0),
            night_sun_elevation_threshold=engine_cfg.get("night_sun_elevation_threshold", 0.0),
        )

        outdoor_cfg = self.config.get("outdoor_reference", {})
        self.outdoor_ref = OutdoorReference(
            camera_reader=self.camera_reader,
            camera_id=outdoor_cfg.get("camera_id", "DemoEntry"),
            sky_roi=outdoor_cfg.get("roi", [0, 0, 640, 180]),
            ground_roi=outdoor_cfg.get("ground_roi", [0, 180, 640, 180]),
            overcast_sky_luma=outdoor_cfg.get("overcast_sky_luma", 0.35),
            overcast_pv_watts=outdoor_cfg.get("overcast_pv_watts", 150.0),
            overcast_min_elevation=outdoor_cfg.get("overcast_min_elevation", 10.0),
        )

        # --------------------------------------------------------- staircase cams
        self.cameras: Dict[str, dict] = {
            camera_id: cfg
            for camera_id, cfg in (self.config.get("staircase_cameras") or {}).items()
            if cfg.get("enabled", True)
        }
        if not self.cameras:
            raise ValueError("config.yaml defines no enabled staircase_cameras")
        self.camera_ids = list(self.cameras)

        self.engine = LightIndexEngine(
            self.cameras,
            dark_threshold=ml_cfg.get("fallback_dark_threshold", 0.18),
            dim_threshold=ml_cfg.get("fallback_dim_threshold", 0.30),
            bright_threshold=engine_cfg.get("bright_luma_threshold", 0.30),
            ema_alpha=engine_cfg.get("ema_alpha", 0.25),
        )

        self.person_tracker = PersonTracker(
            frigate_api_url=frigate_cfg.get("api_url", "http://127.0.0.1:5000"),
            camera_ids=[cfg.get("camera_id", cam) for cam, cfg in self.cameras.items()],
            timeout=frigate_cfg.get("timeout_seconds", 1.5),
            cache_seconds=frigate_cfg.get("snapshot_cache_seconds", 0.75),
        )

        # ------------------------------------------------------------------- ML
        self.classifier = DarknessClassifier(
            model_path=ml_cfg.get("model_path", "data/model.pkl"),
            db_path=ml_cfg.get("db_path", "data/training.db"),
            camera_ids=self.camera_ids,
            min_training_samples=ml_cfg.get("min_training_samples", 200),
            dark_threshold=ml_cfg.get("fallback_dark_threshold", 0.18),
            dim_threshold=ml_cfg.get("fallback_dim_threshold", 0.30),
            retrain_interval_hours=ml_cfg.get("retrain_interval_hours", 6),
            max_train_samples=ml_cfg.get("max_train_samples", 20000),
            max_samples_per_class=ml_cfg.get("max_samples_per_class", 4000),
            retention_days=ml_cfg.get("retention_days", 30),
        )

        # --------------------------------------------------------------- policy
        switches_cfg = self.config.get("switches", {})
        entrance_cfg = switches_cfg.get("entrance", {})
        self.safety = SafetyEnvelope(
            hass_url=ha_cfg.get("url", "http://demo.invalid:8123"),
            hass_token=ha_cfg.get("token", ""),
            switches=switches_cfg,
            occupancy_hold_seconds=engine_cfg.get("occupancy_hold_seconds", 120),
            cooldown_seconds=engine_cfg.get("min_command_cooldown_seconds", 5),
            post_verify_seconds=engine_cfg.get("post_command_verify_seconds", 15),
            evening_on_hour=sched_cfg.get("evening_on_hour", 17),
            evening_on_minute=sched_cfg.get("evening_on_minute", 30),
            morning_off_hour=sched_cfg.get("morning_off_hour", 6),
            morning_off_minute=sched_cfg.get("morning_off_minute", 15),
            entrance_rule=entrance_cfg.get("rule", "night_only"),
            min_model_confidence=ml_cfg.get("min_prediction_confidence", 0.6),
        )
        self.state_refresh_seconds = float(engine_cfg.get("state_refresh_seconds", 5.0))

        # ------------------------------------------------------------------ MQTT
        mqtt_cfg = self.config.get("mqtt", {})
        self.mqtt = MQTTPublisher(
            broker=mqtt_cfg.get("broker", "demo.invalid"),
            port=mqtt_cfg.get("port", 1883),
            username=mqtt_cfg.get("username", ""),
            password=mqtt_cfg.get("password", ""),
            discovery_prefix=mqtt_cfg.get("discovery_prefix", "homeassistant"),
            state_prefix=mqtt_cfg.get("state_topic_prefix", "vail/staircase_automation"),
        )
        self.mqtt_enabled = mqtt_cfg.get("enabled", True)
        if self.mqtt_enabled and self.mqtt.connect():
            self.mqtt.publish_discovery(
                {cam: cfg.get("name", cam) for cam, cfg in self.cameras.items()}
            )

        # ------------------------------------------------------- correction server
        api_cfg = self.config.get("correction_server", {})
        self.correction_server: Optional[CorrectionServer] = None
        if api_cfg.get("enabled", True):
            self.correction_server = CorrectionServer(
                classifier=self.classifier,
                state_provider=self.state_snapshot,
                host=api_cfg.get("host", "0.0.0.0"),
                port=api_cfg.get("port", 8099),
            )
            self.correction_server.start()

        self.poll_interval = float(engine_cfg.get("poll_interval_seconds", 1.0))

    # ------------------------------------------------------------------ helpers

    def _handle_exit(self, signum, frame):
        print(f"\n[{time.strftime('%X')}] Shutdown signal ({signum}) received. Stopping...")
        self.running = False

    def _build_features(
        self,
        assessment,
        outdoor,
        solar,
        switch_on: bool,
    ) -> Dict[str, Any]:
        hour_fraction = time.localtime(assessment.timestamp).tm_hour + (
            time.localtime(assessment.timestamp).tm_min / 60.0
        )
        angle = 2.0 * math.pi * (hour_fraction / 24.0)
        return {
            "stair_luma": assessment.smoothed_luma,
            "window_luma": assessment.window_luma,
            "outdoor_sky_luma": outdoor.sky_luma,
            "outdoor_ground_luma": outdoor.ground_luma,
            "pv_watts": solar.pv_watts,
            "sun_elevation": solar.sun_elevation,
            "sun_azimuth": solar.sun_azimuth,
            "hour_sin": math.sin(angle),
            "hour_cos": math.cos(angle),
            "switch_state": "on" if switch_on else "off",
            "ambient_luma": assessment.ambient_luma,
        }

    def state_snapshot(self) -> Dict[str, Any]:
        with self._state_lock:
            snapshot = dict(self.last_cycle)
        snapshot["model"] = self.classifier.model_info()
        snapshot["config"] = {
            "cameras": {
                cam: {"name": cfg.get("name", cam), "enabled": cfg.get("enabled", True)}
                for cam, cfg in self.cameras.items()
            },
            "staircase_switch": self.safety.staircase.entity_id,
            "entrance_switch": self.safety.entrance.entity_id,
            "entrance_rule": self.safety.entrance_rule,
            "poll_interval_seconds": self.poll_interval,
        }
        return snapshot

    # -------------------------------------------------------------------- cycle

    def single_cycle(self, dry_run: bool = True) -> Dict[str, Any]:
        cycle_start = time.time()
        self._maybe_reconnect_mqtt(cycle_start)

        # Re-read relay states so manual/HA/app changes are respected and Model D
        # bulb subtraction uses the real ON/OFF state.
        if cycle_start - self._last_state_refresh >= self.state_refresh_seconds:
            self._last_state_refresh = cycle_start
            self.safety.refresh_states()

        solar = self.solar_anchor.get_state()
        outdoor = self.outdoor_ref.analyze(solar)
        stair_on = self.safety.staircase_is_on

        assessments: Dict[str, Any] = {}
        failures = []
        for camera_id, cfg in self.cameras.items():
            analysis = self.camera_reader.analyze(
                cfg.get("camera_id", camera_id),
                cfg.get("stair_roi", [40, 60, 400, 520]),
                cfg.get("window_roi"),
            )
            if analysis is None:
                failures.append(camera_id)
                continue
            assessments[camera_id] = self.engine.update(
                camera_id, analysis, solar, outdoor, switch_on=stair_on
            )

        if not assessments:
            return self._outage_cycle(cycle_start, failures, solar, outdoor, dry_run)

        features = {
            camera_id: self._build_features(assessment, outdoor, solar, stair_on)
            for camera_id, assessment in assessments.items()
        }
        predictions = self.classifier.predict_all(features)
        if cycle_start - self._last_sample_log >= self.sample_interval_seconds:
            self._last_sample_log = cycle_start
            for camera_id, feature_vector in features.items():
                self.classifier.log_sample(camera_id, feature_vector, solar)

        person = self.person_tracker.check_any_camera(self.safety.occupancy_hold_seconds)
        decisions = self.safety.evaluate(
            assessments, predictions, person, solar, outdoor, now=cycle_start
        )

        mean_luma = sum(a.smoothed_luma for a in assessments.values()) / len(assessments)
        mean_ambient = sum(a.ambient_luma for a in assessments.values()) / len(assessments)
        mean_index = sum(a.light_index for a in assessments.values()) / len(assessments)
        actuation = self.safety.actuate(decisions, mean_luma, dry_run=dry_run, now=cycle_start)
        verification_faults = self.safety.check_verification(mean_luma, now=cycle_start)

        labels = [predictions[cam].label for cam in assessments]
        ml_label = self.engine.consensus_label(labels)
        # Rule-based fallbacks carry no model certainty; averaging them in would
        # report a fake 1.0 confidence while the model is still bootstrapping.
        model_predictions = [p for p in predictions.values() if p.source == "model"]
        ml_confidence = (
            sum(p.confidence for p in model_predictions) / len(model_predictions)
            if model_predictions
            else 0.0
        )
        ml_source = (
            "fallback"
            if not model_predictions
            else ("model" if len(model_predictions) == len(predictions) else "mixed")
        )
        fault = self.safety.fault_status()
        if verification_faults:
            fault = {
                "fault_detected": True,
                "fault_message": "; ".join(verification_faults),
            }
        if failures:
            fault["fault_detected"] = True
            fault["fault_message"] = (
                (fault.get("fault_message") or "")
                + ("; " if fault.get("fault_message") else "")
                + f"camera unavailable: {', '.join(failures)}"
            )

        telemetry = MQTTPublisher.camera_telemetry(assessments, predictions)
        payload: Dict[str, Any] = {
            "timestamp": round(cycle_start, 2),
            "mode": decisions["staircase"].mode,
            "entrance_mode": decisions["entrance"].mode,
            "reason": decisions["staircase"].reason,
            "entrance_reason": decisions["entrance"].reason,
            # Actuator state changes only when a command is actually applied, so this
            # stays truthful in dry-run mode.
            "switch_state": self.safety.staircase.state,
            "entrance_state": self.safety.entrance.state,
            "desired_state": decisions["staircase"].desired_state,
            "desired_entrance_state": decisions["entrance"].desired_state,
            "luma": round(mean_luma, 4),
            "ambient_luma": round(mean_ambient, 4),
            "light_index": round(mean_index, 4),
            "outdoor_brightness": round(outdoor.brightness_index, 4),
            "outdoor_sky_luma": round(outdoor.sky_luma, 4),
            "outdoor_overcast": outdoor.is_overcast,
            "ml_prediction": ml_label,
            "ml_confidence": round(ml_confidence, 4),
            "ml_source": ml_source,
            "is_dark": any(a.is_dark for a in assessments.values()),
            "consensus_dark": self.engine.consensus_dark(list(assessments.values())),
            "is_occluded": any(a.is_occluded for a in assessments.values()),
            "person_present": person.is_present,
            "person_seconds_since": round(person.seconds_since_last, 1),
            "person_cameras": person.cameras_with_person,
            "person_stale": person.stale,
            "is_night": self.safety.is_night_period(cycle_start, solar),
            "solar_data_ok": solar.data_available,
            "sun_elevation": solar.sun_elevation,
            "sun_azimuth": solar.sun_azimuth,
            "pv_watts": solar.pv_watts,
            "fault_detected": fault["fault_detected"],
            "fault_message": fault["fault_message"],
            "camera_failures": failures,
            "actuation": actuation,
            "dry_run": dry_run,
            "cameras": telemetry["nested"],
        }
        payload.update(telemetry["flat"])
        self.mqtt.publish_state(payload)

        with self._state_lock:
            self.last_cycle = payload

        self._log_cycle(payload, decisions)
        self._maybe_retrain(cycle_start)
        return payload

    def _log_cycle(self, payload: Dict[str, Any], decisions: Dict[str, Any]) -> None:
        now = time.time()
        transition = payload["switch_state"] != payload["desired_state"]
        if now - self._last_loop_log < 10.0 and not transition and not payload["actuation"]:
            return
        self._last_loop_log = now
        flags = []
        if payload["person_present"]:
            flags.append(f"person({payload['person_seconds_since']:.0f}s)")
        if payload["fault_detected"]:
            flags.append("FAULT")
        if payload["camera_failures"]:
            flags.append("camera-gap")
        suffix = (" | " + " ".join(flags)) if flags else ""
        print(
            f"[{time.strftime('%X')}] [{payload['mode']}] "
            f"luma {payload['luma']:.3f} (amb {payload['ambient_luma']:.3f}) | "
            f"outdoor {payload['outdoor_brightness']:.3f} | ML {payload['ml_prediction']} "
            f"({payload['ml_confidence']:.2f}) | stairs {payload['switch_state'].upper()} | "
            f"entrance {payload['entrance_state'].upper()}{suffix} | {payload['reason']}"
        )

    def _maybe_reconnect_mqtt(self, now: float) -> None:
        if not self.mqtt_enabled:
            return
        if self.mqtt.connected:
            if not self._mqtt_was_connected:
                # Broker/HA came back (paho reconnects on its own): refresh discovery.
                self._mqtt_was_connected = True
                self.mqtt.publish_discovery(
                    {cam: cfg.get("name", cam) for cam, cfg in self.cameras.items()}
                )
            return
        self._mqtt_was_connected = False
        if now - self._last_mqtt_attempt < 30.0:
            return
        self._last_mqtt_attempt = now
        if self.mqtt.connect():
            self._mqtt_was_connected = True
            self.mqtt.publish_discovery(
                {cam: cfg.get("name", cam) for cam, cfg in self.cameras.items()}
            )

    def _outage_cycle(
        self,
        cycle_start: float,
        failures: list,
        solar: Any,
        outdoor: Any,
        dry_run: bool,
    ) -> Dict[str, Any]:
        """No staircase frames: keep the night safety floor instead of doing nothing."""
        decisions = self.safety.evaluate_outage(solar, now=cycle_start)
        person = self.person_tracker.last

        if decisions is None:
            print(
                f"[{time.strftime('%X')}] ⚠️  No staircase camera frames "
                f"(failed: {', '.join(failures)}); holding current switch state"
            )
            payload: Dict[str, Any] = {
                "timestamp": round(cycle_start, 2),
                "mode": "OUTAGE_HOLD",
                "reason": "No camera data during daylight; holding current state",
                "desired_state": self.safety.staircase.state,
                "desired_entrance_state": self.safety.entrance.state,
                "switch_state": self.safety.staircase.state,
                "entrance_state": self.safety.entrance.state,
                "luma": 0.0,
                "ambient_luma": 0.0,
                "outdoor_brightness": round(outdoor.brightness_index, 4),
                "ml_prediction": "UNKNOWN",
                "ml_confidence": 0.0,
                "ml_source": "none",
                "person_present": bool(person.is_present) if person else True,
                "person_seconds_since": round(person.seconds_since_last, 1) if person else 0.0,
                "person_cameras": list(person.cameras_with_person) if person else [],
                "person_stale": True,
                "is_night": self.safety.is_night_period(cycle_start, solar),
                "solar_data_ok": solar.data_available,
                "fault_detected": True,
                "fault_message": f"camera unavailable: {', '.join(failures)}",
                "camera_failures": failures,
                "actuation": {},
                "dry_run": dry_run,
            }
            for camera_id, cfg in self.cameras.items():
                payload[f"luma_{slug(cfg.get('camera_id', camera_id))}"] = 0.0
        else:
            actuation = self.safety.actuate(
                decisions, 0.0, dry_run=dry_run, now=cycle_start
            )
            faults = self.safety.check_verification(None, now=cycle_start)
            fault = self.safety.fault_status()
            if faults:
                fault = {"fault_detected": True, "fault_message": "; ".join(faults)}
            fault["fault_detected"] = True
            fault["fault_message"] = (
                (fault.get("fault_message") or "")
                + ("; " if fault.get("fault_message") else "")
                + f"camera unavailable: {', '.join(failures)}"
            )
            payload = {
                "timestamp": round(cycle_start, 2),
                "mode": decisions["staircase"].mode,
                "entrance_mode": decisions["entrance"].mode,
                "reason": decisions["staircase"].reason,
                "entrance_reason": decisions["entrance"].reason,
                "desired_state": decisions["staircase"].desired_state,
                "desired_entrance_state": decisions["entrance"].desired_state,
                "switch_state": self.safety.staircase.state,
                "entrance_state": self.safety.entrance.state,
                "luma": 0.0,
                "ambient_luma": 0.0,
                "outdoor_brightness": round(outdoor.brightness_index, 4),
                "ml_prediction": "UNKNOWN",
                "ml_confidence": 0.0,
                "ml_source": "none",
                "person_present": bool(person.is_present) if person else True,
                "person_seconds_since": round(person.seconds_since_last, 1) if person else 0.0,
                "person_cameras": list(person.cameras_with_person) if person else [],
                "person_stale": True,
                "is_night": True,
                "solar_data_ok": solar.data_available,
                "fault_detected": fault["fault_detected"],
                "fault_message": fault["fault_message"],
                "camera_failures": failures,
                "actuation": actuation,
                "dry_run": dry_run,
            }

        self.mqtt.publish_state(payload)
        with self._state_lock:
            self.last_cycle = payload
        self._log_cycle(payload, decisions or {})
        self._maybe_retrain(cycle_start)
        return payload

    def _maybe_retrain(self, now: float) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return
        if self.classifier.retrain_due(now):
            # Fitting GBDTs and permutation importance takes seconds; never block the
            # 1 Hz control loop (a manual correction forces an immediate retrain).
            def _train() -> None:
                try:
                    result = self.classifier.retrain()
                    trained = [cam for cam, info in result.items() if info.get("trained")]
                    if trained:
                        print(f"[{time.strftime('%X')}] [ML] Retrained: {', '.join(trained)}")
                except Exception as exc:
                    print(f"[ML] Retrain failed: {exc}")

            self._retrain_thread = threading.Thread(
                target=_train, name="ml-retrain", daemon=True
            )
            self._retrain_thread.start()

        if now - self._last_prune > 86400.0:
            self._last_prune = now
            try:
                pruned = self.classifier.prune()
                if pruned:
                    print(f"[ML] Pruned {pruned} samples older than retention window")
            except Exception as exc:
                print(f"[ML] Prune failed: {exc}")

    # ----------------------------------------------------------------- main loop

    def run(self) -> None:
        print("=" * 78)
        print("🪜 VAIL multi-camera adaptive staircase lighting (v2)")
        print(f"Cameras: {', '.join(self.cameras)}")
        print(f"Outdoor reference: {self.outdoor_ref.camera_id}")
        print(f"Staircase switch: {self.safety.staircase.entity_id}")
        print(f"Entrance switch:  {self.safety.entrance.entity_id} ({self.safety.entrance_rule})")
        print(f"Poll interval: {self.poll_interval:.1f}s | ML retrain: "
              f"{self.classifier.retrain_interval_seconds / 3600.0:.1f}h")
        if self.correction_server is not None:
            print(f"Correction API: http://0.0.0.0:{self.correction_server.port}")
        print("=" * 78)

        while self.running:
            started = time.time()
            try:
                self.single_cycle(dry_run=False)
            except Exception as exc:
                print(f"[{time.strftime('%X')}] ⚠️  Cycle error: {exc}")
            elapsed = time.time() - started
            time.sleep(max(0.1, self.poll_interval - elapsed))

        self.shutdown()

    def shutdown(self) -> None:
        self.running = False
        if self.correction_server is not None:
            self.correction_server.stop()
        if self.mqtt_enabled:
            self.mqtt.disconnect()
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            # Let an in-flight retrain finish so it cannot write into a torn-down store.
            self._retrain_thread.join(timeout=120.0)
        print("Service cleanly exited.")

    # -------------------------------------------------------------- calibration

    def write_calibration_frames(self, output_dir: str = CALIBRATION_DIR) -> Dict[str, str]:
        """Dump snapshots with ROIs drawn on them so config ROIs can be verified."""
        from PIL import ImageDraw

        os.makedirs(output_dir, exist_ok=True)
        written: Dict[str, str] = {}

        targets = [
            (
                self.outdoor_ref.camera_id,
                [
                    (self.outdoor_ref.sky_roi, "sky_roi", "yellow"),
                    (self.outdoor_ref.ground_roi, "ground_roi", "cyan"),
                ],
            )
        ]
        for camera_id, cfg in self.cameras.items():
            targets.append(
                (
                    cfg.get("camera_id", camera_id),
                    [
                        (cfg.get("stair_roi", [40, 60, 400, 520]), "stair_roi", "red"),
                        (cfg.get("window_roi", [20, 20, 100, 100]), "window_roi", "cyan"),
                    ],
                )
            )

        for camera_id, rois in targets:
            image = self.camera_reader.frame_as_image(camera_id)
            if image is None:
                print(f"[CALIBRATE] {camera_id}: no snapshot available")
                continue
            draw = ImageDraw.Draw(image)
            width, height = image.size
            for roi, label, colour in rois:
                x, y, rw, rh = (int(v) for v in roi)
                draw.rectangle([x, y, x + rw, y + rh], outline=colour, width=3)
                draw.text((max(0, x) + 4, max(0, y) + 4), label, fill=colour)
                if x < 0 or y < 0 or x + rw > width or y + rh > height:
                    print(
                        f"[CALIBRATE] {camera_id}: {label} {roi} exceeds frame "
                        f"{width}x{height} and will be clamped"
                    )
            path = os.path.join(output_dir, f"{camera_id}.jpg")
            image.save(path, quality=90)
            written[camera_id] = path
            print(f"[CALIBRATE] {camera_id} ({width}x{height}) -> {path}")
        return written


def main() -> None:
    args = sys.argv[1:]
    config_path = next((arg for arg in args if not arg.startswith("-")), "config.yaml")
    service = LightsAndCameraService(config_path)

    if "--calibrate" in args:
        service.write_calibration_frames()
        service.shutdown()
        return

    if "--once" in args:
        dry_run = "--actuate" not in args
        payload = service.single_cycle(dry_run=dry_run)
        print(json.dumps(payload, indent=2, default=str))
        service.shutdown()
        return

    service.run()


if __name__ == "__main__":
    main()
