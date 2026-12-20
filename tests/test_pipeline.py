"""Offline tests for the v2 pipeline.

No camera, Home Assistant, Frigate or MQTT traffic: snapshots and sensor readings are
stubbed, the HA URL points to a closed local port and actuation always runs in dry-run
mode, so the live staircase relay can never be touched by this suite.

Run with:  venv/bin/python3 -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import time
import unittest

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera_reader import CameraAnalysis
from light_index_engine import CameraAssessment
from main import LightsAndCameraService
from ml_classifier import DarknessClassifier, Prediction
from person_tracker import PersonState
from safety_envelope import SafetyEnvelope
from solar_anchor import SolarAnchorState
from training_store import FEATURE_COLUMNS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_config(tmpdir):
    with open(os.path.join(PROJECT_ROOT, "config.yaml")) as handle:
        config = yaml.safe_load(handle)
    config["home_assistant"]["url"] = "http://127.0.0.1:9"
    config["frigate"]["api_url"] = "http://127.0.0.1:9"
    config["mqtt"]["enabled"] = False
    config["correction_server"]["enabled"] = False
    config["ml"]["model_path"] = os.path.join(tmpdir, "model.pkl")
    config["ml"]["db_path"] = os.path.join(tmpdir, "training.db")
    config["engine"]["min_command_cooldown_seconds"] = 0
    # Pin the wall-clock schedule so the suite does not change behaviour after 17:30;
    # the night tests use a NIGHT solar state instead.
    config["schedule"]["evening_on_hour"] = 23
    config["schedule"]["evening_on_minute"] = 59
    config["schedule"]["morning_off_hour"] = 0
    config["schedule"]["morning_off_minute"] = 0
    path = os.path.join(tmpdir, "config.yaml")
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle)
    return path


def frame(brightness):
    return np.full((640, 480, 3), brightness, dtype=np.float32)


DAY = SolarAnchorState(45.0, False, 4200.0, False, None, 180.0)
NIGHT = SolarAnchorState(-12.0, True, 0.0, True, None, 90.0)
NOBODY = PersonState(
    is_present=False,
    cameras_with_person=[],
    seconds_since_last=9999.0,
    active_camera="",
    healthy=True,
)
SOMEONE = PersonState(
    is_present=True,
    cameras_with_person=["DemoB"],
    seconds_since_last=4.0,
    active_camera="DemoB",
    healthy=True,
)


class StubService:
    """Wraps a real service with stubbed data sources and no live side effects."""

    def __init__(self, tmpdir, brightness=0.30):
        self.tmpdir = tmpdir
        self.service = LightsAndCameraService(make_config(tmpdir))
        self.brightness = brightness
        self.solar = DAY
        self.person = NOBODY
        self.published = []

        service = self.service
        service.camera_reader.fetch_snapshot = self._snapshot
        service.solar_anchor.get_state = lambda: self.solar
        service.person_tracker.check_any_camera = lambda hold_seconds=120.0: self.person
        service.mqtt.publish_state = self.published.append
        # Actuators read state from a closed port; pin them so decisions are stable.
        service.safety.staircase.state = "off"
        service.safety.entrance.state = "off"

    def _snapshot(self, camera_id):
        if camera_id == self.service.outdoor_ref.camera_id:
            return frame(0.55)
        if getattr(self, "cameras_down", False):
            return None
        return frame(self.brightness)

    def cycle(self, dry_run=True):
        return self.service.single_cycle(dry_run=dry_run)

    def shutdown(self):
        self.service.shutdown()


class ConfigTests(unittest.TestCase):
    def test_frigate_timeout_is_numeric(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_config(tmp)
            with open(path) as handle:
                config = yaml.safe_load(handle)
        self.assertIsInstance(config["frigate"]["timeout_seconds"], float)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.stub = StubService(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self.stub.shutdown)

    def test_dark_consensus_commands_lights_on(self):
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "SAFETY_DARK")
        self.assertTrue(payload["consensus_dark"])
        self.assertEqual(payload["desired_state"], "on")
        self.assertEqual(payload["actuation"]["staircase"]["command"], "on")
        # Dry run must not claim the relay changed.
        self.assertEqual(payload["switch_state"], "off")
        self.assertEqual(payload["entrance_state"], "off")
        self.assertEqual(len(payload["camera_failures"]), 0)

    def test_dim_without_person_stays_off(self):
        self.stub.brightness = 0.50  # sRGB 0.50 -> ~0.22 linear luma
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "DAY_IDLE")
        self.assertEqual(payload["desired_state"], "off")
        self.assertEqual(payload["actuation"]["staircase"]["command"], None)

    def test_dim_with_person_turns_lights_on(self):
        self.stub.brightness = 0.50
        self.stub.person = SOMEONE
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "OCCUPANCY")
        self.assertEqual(payload["desired_state"], "on")

    def test_bright_with_person_stays_off(self):
        self.stub.brightness = 0.65  # ~0.39 linear luma
        self.stub.person = SOMEONE
        payload = self.stub.cycle()
        self.assertEqual(payload["desired_state"], "off")

    def test_night_forces_both_switches_on(self):
        self.stub.brightness = 0.65
        self.stub.solar = NIGHT
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "NIGHT_FULL_TIME")
        self.assertEqual(payload["desired_state"], "on")
        self.assertEqual(payload["desired_entrance_state"], "on")

    def test_daytime_camera_outage_holds_state(self):
        self.stub.cameras_down = True
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "OUTAGE_HOLD")
        self.assertEqual(payload["switch_state"], "off")
        self.assertEqual(payload["desired_state"], "off")
        self.assertTrue(payload["fault_detected"])

    def test_night_camera_outage_still_forces_lighting(self):
        self.stub.cameras_down = True
        self.stub.solar = NIGHT
        payload = self.stub.cycle()
        self.assertEqual(payload["mode"], "NIGHT_OUTAGE")
        self.assertEqual(payload["desired_state"], "on")
        self.assertEqual(payload["desired_entrance_state"], "on")
        self.assertTrue(payload["fault_detected"])

    def test_cycle_logs_training_samples(self):
        self.stub.cycle()
        counts = self.stub.service.classifier.store.label_counts("DemoB")
        self.assertEqual(sum(counts.values()), 1)
        self.assertGreaterEqual(counts["DARK"], 1)

    def test_samples_trigger_training(self):
        classifier = self.stub.service.classifier
        now = time.time()
        rng = np.random.default_rng(0)
        for camera_id in classifier.camera_ids:
            for index in range(classifier.min_training_samples + 20):
                ambient = float(rng.choice([0.05, 0.12, 0.24, 0.45]))
                classifier.log_sample(
                    camera_id,
                    {
                        "stair_luma": ambient,
                        "window_luma": min(1.0, ambient * 2),
                        "outdoor_sky_luma": 0.4,
                        "outdoor_ground_luma": 0.2,
                        "pv_watts": 3000.0,
                        "sun_elevation": 40.0,
                        "sun_azimuth": 180.0,
                        "hour_sin": 0.5,
                        "hour_cos": 0.5,
                        "switch_state": "off",
                        "ambient_luma": ambient,
                    },
                    timestamp=now - 500 + index,
                )
        result = classifier.retrain()
        for camera_id in classifier.camera_ids:
            self.assertTrue(result[camera_id]["trained"], result[camera_id])
            prediction = classifier.predict(
                camera_id,
                {"ambient_luma": 0.24, "stair_luma": 0.24, "switch_state": "off"},
            )
            self.assertEqual(prediction.source, "model", prediction)
            self.assertIn(prediction.label, ("BRIGHT", "DIM", "DARK"))


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.classifier = DarknessClassifier(
            os.path.join(self._tmp.name, "model.pkl"),
            os.path.join(self._tmp.name, "training.db"),
            ["DemoB"],
            min_training_samples=200,
        )

    def test_fallback_thresholds(self):
        self.assertEqual(
            self.classifier.predict("DemoB", {"stair_luma": 0.1}).label, "DARK"
        )
        self.assertEqual(
            self.classifier.predict("DemoB", {"ambient_luma": 0.24}).label, "DIM"
        )
        self.assertEqual(
            self.classifier.predict("DemoB", {"ambient_luma": 0.5}).label, "BRIGHT"
        )

    def test_night_auto_label_is_dark(self):
        self.assertEqual(
            self.classifier.auto_label({"ambient_luma": 0.6}, NIGHT), "DARK"
        )

    def test_correction_marks_samples_and_requests_retrain(self):
        now = time.time()
        features = {column: 0.1 for column in FEATURE_COLUMNS}
        features["switch_state"] = "off"
        for index in range(3):
            self.classifier.log_sample(
                "DemoB", features, timestamp=now - 3 + index
            )
        result = self.classifier.apply_correction(
            "should_be_off", reason="test", window_seconds=10
        )
        self.assertEqual(result["label"], "BRIGHT")
        self.assertEqual(result["cameras"][0]["updated_samples"], 3)
        rows = self.classifier.store.fetch_samples("DemoB")
        self.assertTrue(all(row["effective_label"] == "BRIGHT" for row in rows))

    def test_unknown_camera_rejected(self):
        with self.assertRaises(ValueError):
            self.classifier.apply_correction("should_be_on", camera_id="attic")

    def test_correction_server_routes(self):
        from correction_server import CorrectionServer

        server = CorrectionServer(self.classifier, lambda: {"mode": "DAY_IDLE"}, port=0)
        status, payload = server.handle_request("GET", "/health", None)
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        status, payload = server.handle_request("GET", "/status", None)
        self.assertEqual(payload["mode"], "DAY_IDLE")
        status, payload = server.handle_request("GET", "/model", None)
        self.assertEqual(status, 200)
        self.assertIn("models", payload)
        status, payload = server.handle_request(
            "POST", "/correct", json.dumps({"action": "should_be_on"})
        )
        self.assertEqual(status, 200)
        status, payload = server.handle_request(
            "POST", "/correct", json.dumps({"action": "nonsense"})
        )
        self.assertEqual(status, 400)


class TelemetryTests(unittest.TestCase):
    def test_flat_luma_uses_smoothed_value(self):
        from mqtt_publisher import MQTTPublisher

        assessment = CameraAssessment(
            camera_id="DemoB",
            name="Second floor",
            mean_luma=0.25,
            smoothed_luma=0.24,
            window_luma=0.05,
            ambient_luma=0.24,
            light_index=0.4,
            slope=0.0,
            event="STABLE",
            is_dark=False,
            is_dim=True,
            is_occluded=False,
            baseline=0.6,
            timestamp=time.time(),
        )
        flat = MQTTPublisher.camera_telemetry({"DemoB": assessment})["flat"]
        self.assertEqual(flat["luma_demob"], 0.24)  # smoothed luma


class PersonTrackerTests(unittest.TestCase):
    def setUp(self):
        from person_tracker import PersonTracker

        self.tracker = PersonTracker("http://127.0.0.1:9", ["a", "b", "c"])

    def test_recent_event_list_finds_active_person_behind_newer_ended_event(self):
        from unittest.mock import Mock

        now = time.time()
        session = self.tracker._sessions["a"]
        session.get = Mock()
        response = session.get.return_value
        response.status_code = 200
        response.json.return_value = [
            {"start_time": now - 10, "end_time": now - 5},
            {"start_time": now - 60, "end_time": None},
        ]

        self.assertEqual(self.tracker.camera_seconds_since_person("a"), 0.0)
        session.get.assert_called_once()
        self.assertNotIn("in_progress", session.get.call_args.kwargs["params"])

    def test_partial_camera_failure_assumes_occupancy(self):
        values = {"a": 500.0, "b": None, "c": 500.0}
        self.tracker.camera_seconds_since_person = lambda cam: values[cam]
        state = self.tracker.check_any_camera(hold_seconds=120)
        self.assertTrue(state.is_present)
        self.assertTrue(state.stale)
        self.assertFalse(state.healthy)

    def test_total_failure_assumes_occupancy(self):
        self.tracker.camera_seconds_since_person = lambda cam: None
        state = self.tracker.check_any_camera(hold_seconds=120)
        self.assertTrue(state.is_present)
        self.assertTrue(state.stale)


class ActuatorTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, state):
            self.status_code = 200
            self._state = state

        def json(self):
            return {"state": self._state}

    class FakeSession:
        def __init__(self, state="off"):
            self.state = state
            self.posts = []

        def get(self, url, headers=None, timeout=None):
            return ActuatorTests.FakeResponse(self.state)

        def post(self, url, headers=None, json=None, timeout=None):
            self.posts.append(json["entity_id"])
            self.state = "on" if url.endswith("turn_on") else "off"
            return ActuatorTests.FakeResponse(self.state)

    def setUp(self):
        self.safety = SafetyEnvelope(
            "http://127.0.0.1:9",
            "token",
            {
                "staircase": {"entity_id": "switch.stairs", "name": "Stairs"},
                "entrance": {"entity_id": "switch.entrance", "name": "Entrance"},
            },
            cooldown_seconds=0,
            post_verify_seconds=5,
            evening_on_hour=23,
            evening_on_minute=59,
            morning_off_hour=0,
            morning_off_minute=0,
        )
        self.session = self.FakeSession("off")
        self.safety.staircase.session = self.session
        self.safety.entrance.session = self.session
        self.safety.staircase.state = "off"
        self.safety.entrance.state = "off"

    def decisions(self, desired={"staircase": "on", "entrance": "on"}):
        from safety_envelope import SwitchDecision

        return {
            "staircase": SwitchDecision(
                "Stairs", "switch.stairs", desired["staircase"], "off", "TEST", "test"
            ),
            "entrance": SwitchDecision(
                "Entrance",
                "switch.entrance",
                desired["entrance"],
                "off",
                "TEST",
                "test",
            ),
        }

    def test_applied_command_updates_state_and_verifies(self):
        results = self.safety.actuate(self.decisions(), 0.10, dry_run=False)
        self.assertTrue(results["staircase"]["applied"])
        self.assertEqual(self.safety.staircase.state, "on")
        self.assertEqual(self.session.posts, ["switch.stairs", "switch.entrance"])
        faults = self.safety.check_verification(0.30, now=time.time() + 10)
        self.assertEqual(faults, [])

    def test_dry_run_never_calls_home_assistant(self):
        results = self.safety.actuate(self.decisions(), 0.10, dry_run=True)
        self.assertFalse(results["staircase"]["applied"])
        self.assertEqual(self.session.posts, [])
        self.assertEqual(self.safety.staircase.state, "off")

    def test_turning_off_cancels_luma_verification(self):
        self.safety.actuate(
            self.decisions({"staircase": "on", "entrance": "off"}), 0.10, dry_run=False
        )
        self.assertTrue(self.safety._luma_verify_pending)
        self.safety.actuate(
            self.decisions({"staircase": "off", "entrance": "off"}), 0.40, dry_run=False
        )
        self.assertFalse(self.safety._luma_verify_pending)
        faults = self.safety.check_verification(0.40, now=time.time() + 30)
        self.assertEqual(faults, [])

    def test_stale_solar_does_not_force_night(self):
        noon = time.mktime(time.strptime("2026-06-21 12:00", "%Y-%m-%d %H:%M"))
        stale = SolarAnchorState(
            sun_elevation=-10.0,
            is_sun_below_horizon=True,
            pv_watts=0.0,
            is_night=True,
            timestamp=noon,
            data_available=False,
        )
        self.assertFalse(self.safety.is_night_period(noon, stale))
        fresh = SolarAnchorState(
            sun_elevation=-10.0,
            is_sun_below_horizon=True,
            pv_watts=0.0,
            is_night=True,
            timestamp=noon,
            data_available=True,
        )
        self.assertTrue(self.safety.is_night_period(noon, fresh))

    def test_verify_reports_unresponsive_relay(self):
        self.safety.actuate(self.decisions({"staircase": "on", "entrance": "off"}), 0.10, dry_run=False)
        self.session.state = "off"  # relay never switched
        faults = self.safety.check_verification(0.10, now=time.time() + 10)
        self.assertTrue(any("expected 'on'" in fault for fault in faults), faults)
        self.assertTrue(self.safety.fault_status()["fault_detected"])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.safety = SafetyEnvelope(
            "http://127.0.0.1:9",
            "token",
            {
                "staircase": {"entity_id": "switch.stairs", "name": "Stairs"},
                "entrance": {"entity_id": "switch.entrance", "name": "Entrance"},
            },
            evening_on_hour=23,
            evening_on_minute=59,
            morning_off_hour=0,
            morning_off_minute=0,
        )
        self.safety.staircase.state = "off"
        self.safety.entrance.state = "off"

    def assessment(self, camera_id, dark=False, dim=False):
        value = 0.10 if dark else (0.24 if dim else 0.60)
        return CameraAssessment(
            camera_id=camera_id,
            name=camera_id,
            mean_luma=value,
            smoothed_luma=value,
            window_luma=0.05,
            ambient_luma=value,
            light_index=0.4,
            slope=0.0,
            event="STABLE",
            is_dark=dark,
            is_dim=dim,
            is_occluded=False,
            baseline=0.6,
            timestamp=time.time(),
        )

    def test_single_dark_camera_does_not_force_lights(self):
        states = {
            "a": self.assessment("a", dark=True),
            "b": self.assessment("b"),
            "c": self.assessment("c"),
        }
        predictions = {
            "a": Prediction("a", "DARK", 1.0, "model"),
            "b": Prediction("b", "BRIGHT", 1.0, "model"),
            "c": Prediction("c", "BRIGHT", 1.0, "model"),
        }
        decisions = self.safety.evaluate(states, predictions, NOBODY, DAY)
        self.assertEqual(decisions["staircase"].desired_state, "off")

    def test_missing_predictions_fall_back_to_measurements(self):
        states = {
            "a": self.assessment("a", dark=True),
            "b": self.assessment("b", dark=True),
        }
        decisions = self.safety.evaluate(states, {}, NOBODY, DAY)
        self.assertEqual(decisions["staircase"].desired_state, "on")

    def test_low_confidence_predictions_yield_to_measurements(self):
        states = {"a": self.assessment("a"), "b": self.assessment("b")}
        predictions = {
            "a": Prediction("a", "DARK", 0.4, "model"),
            "b": Prediction("b", "DARK", 0.4, "model"),
        }
        decisions = self.safety.evaluate(states, predictions, NOBODY, DAY)
        self.assertEqual(decisions["staircase"].desired_state, "off")

    def test_entrance_follow_rule(self):
        safety = SafetyEnvelope(
            "http://127.0.0.1:9",
            "token",
            {
                "staircase": {"entity_id": "switch.stairs"},
                "entrance": {"entity_id": "switch.entrance"},
            },
            entrance_rule="follow_staircase",
            evening_on_hour=23,
            evening_on_minute=59,
            morning_off_hour=0,
            morning_off_minute=0,
        )
        states = {"a": self.assessment("a", dark=True), "b": self.assessment("b", dark=True)}
        decisions = safety.evaluate(states, {}, NOBODY, DAY)
        self.assertEqual(decisions["entrance"].desired_state, "on")


if __name__ == "__main__":
    unittest.main(verbosity=2)
