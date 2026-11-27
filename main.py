#!/usr/bin/env python3
"""Staircase Lights Automation Daemon.

Focuses exclusively on the Second Stair Camera (DemoB).
Implements:
- Direct 24/7 video analysis of DemoB camera ROI
- FULL-TIME NIGHT OPERATION: Continuous light until morning sunrise (matches HA baseline, NO power-saving cutoff)
- DAYTIME ML OCCLUSION & PERSON-GATED OPERATION:
  * Detects when the staircase becomes dark (overhead midday sun or sun angles occluding window light)
  * Detects when a person arrives / uses the stairs during the day
  * Turns ON appropriately when dark and person is present, holding for occupancy duration
  * Turns OFF during day when person departs or daylight brightens stairwell
- Deterministic safety envelope and Home Assistant actuation
- Model D verification and MQTT reporting
"""

import sys
import time
import signal
import yaml
from camera_reader import CameraReader
from solar_anchor import SolarAnchor
from light_index_engine import LightIndexEngine
from safety_envelope import SafetyEnvelope
from mqtt_publisher import MQTTPublisher


class StaircaseAutomationService:
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.running = True
        signal.signal(signal.SIGINT, self._handle_exit)
        signal.signal(signal.SIGTERM, self._handle_exit)

        # 1. Camera Reader
        frigate_cfg = self.config.get("frigate", {})
        self.camera_reader = CameraReader(
            frigate_api_url=frigate_cfg.get("api_url", "http://127.0.0.1:5000"),
            timeout=frigate_cfg.get("timeout_seconds", 3.0),
        )

        # 2. Solar Anchor
        ha_cfg = self.config.get("home_assistant", {})
        eng_cfg = self.config.get("engine", {})
        self.solar_anchor = SolarAnchor(
            hass_url=ha_cfg.get("url", "http://demo.invalid:8123"),
            hass_token=ha_cfg.get("token", ""),
            sun_entity=ha_cfg.get("sun_entity", "sun.sun"),
            solar_entity=ha_cfg.get("solar_entity", "sensor.production"),
            night_solar_threshold=eng_cfg.get("night_solar_threshold_watts", 20.0),
            night_sun_elevation_threshold=eng_cfg.get("night_sun_elevation_threshold", 0.0),
        )

        # 3. Light Index Engine (configured for DemoB staircase)
        self.zones = self.config.get("zones", {})
        self.engine = LightIndexEngine(self.zones)

        # 4. Safety Envelope (Full-time Night + Daytime Adaptive)
        sched_cfg = self.config.get("schedule", {})
        self.safety = SafetyEnvelope(
            hass_url=ha_cfg.get("url", "http://demo.invalid:8123"),
            hass_token=ha_cfg.get("token", ""),
            switches=ha_cfg.get("controlled_switches", []),
            occupancy_hold_seconds=eng_cfg.get("occupancy_hold_seconds", 90),
            dark_streak_seconds=eng_cfg.get("dark_streak_seconds_to_on", 3),
            bright_streak_seconds=eng_cfg.get("bright_streak_seconds_to_off", 30),
            cooldown_seconds=eng_cfg.get("min_command_cooldown_seconds", 5),
            post_verify_seconds=eng_cfg.get("post_command_verify_seconds", 15),
            morning_off_hour=sched_cfg.get("morning_off_hour", 6),
            morning_off_minute=sched_cfg.get("morning_off_minute", 15),
            evening_on_hour=sched_cfg.get("evening_on_hour", 17),
            evening_on_minute=sched_cfg.get("evening_on_minute", 30),
        )

        # 5. MQTT Publisher
        mqtt_cfg = self.config.get("mqtt", {})
        self.mqtt = MQTTPublisher(
            broker=mqtt_cfg.get("broker", "demo.invalid"),
            port=mqtt_cfg.get("port", 1883),
            username=mqtt_cfg.get("username", ""),
            password=mqtt_cfg.get("password", ""),
            discovery_prefix=mqtt_cfg.get("discovery_prefix", "homeassistant"),
            state_prefix=mqtt_cfg.get("state_topic_prefix", "vail/staircase_automation"),
        )
        if mqtt_cfg.get("enabled", True):
            self.mqtt.connect()
            self.mqtt.publish_discovery()

        self.poll_interval = eng_cfg.get("poll_interval_seconds", 1.0)

    def _handle_exit(self, signum, frame):
        print(f"\n[{time.strftime('%X')}] Shutdown signal ({signum}) received. Stopping...")
        self.running = False

    def run(self):
        print("=" * 75)
        print("🪜 VAIL Staircase Lights Automation Daemon (Camera-First ML)")
        print(f"Target Camera: DemoB")
        print(f"Actuator Switches: {self.safety.switches}")
        print("Modes:")
        print("  - Night: Full-Time continuous ON until morning sunrise (NO analysis/shutoffs)")
        print("  - Day: 24/7 ML video analysis for overhead sun occlusion & person arrival")
        print("=" * 75)

        zone_key = "DemoB"
        zone_cfg = self.zones.get(zone_key, {})
        camera_id = zone_cfg.get("camera_id", "DemoB")
        roi = zone_cfg.get("roi", [40, 60, 400, 520])
        sky_roi = zone_cfg.get("sky_roi", [20, 20, 100, 100])

        cycle = 0
        last_log_state = ""
        while self.running:
            start_t = time.time()
            cycle += 1

            # A. Fetch Solar Anchor
            solar_state = self.solar_anchor.get_state()

            # B. Analyze Second Stair Camera
            stats = self.camera_reader.analyze_zone(camera_id, roi, sky_roi)
            if not stats:
                time.sleep(self.poll_interval)
                continue

            # Update zone with current switch state so ambient (natural) luma is calculated
            assessment = self.engine.update_zone(
                zone_id=zone_key,
                stats=stats,
                solar=solar_state,
                switch_state=self.safety.current_switch_state,
            )

            # C. Check Frigate Person Presence
            person_present, person_secs_ago = self.camera_reader.get_person_presence(
                camera_id,
                hold_seconds=self.safety.occupancy_hold_seconds,
            )

            # D. Evaluate Safety Envelope
            decision = self.safety.evaluate_and_act(
                staircase_is_dark=assessment.is_dark,
                solar=solar_state,
                assessment=assessment,
                person_present=person_present,
                person_secs_ago=person_secs_ago,
            )

            # E. Publish State via MQTT
            state_payload = {
                "timestamp": round(start_t, 2),
                "mode": decision["mode"],
                "luma": assessment.smoothed_luma,
                "ambient_luma": decision["ambient_luma"],
                "light_index": assessment.light_index,
                "is_dark": assessment.is_dark,
                "is_occluded": assessment.is_occluded,
                "event": assessment.event,
                "person_present": person_present,
                "person_secs_ago": decision["person_secs_ago"],
                "switch_state": decision["switch_state"],
                "desired_state": decision["desired_state"],
                "reason": decision["reason"],
                "sun_elevation": solar_state.sun_elevation,
                "pv_watts": solar_state.pv_watts,
                "is_night": solar_state.is_night,
                "fault_detected": decision["fault_detected"],
                "fault_message": decision["fault_message"],
            }
            self.mqtt.publish_state(state_payload)

            # F. Console Log (periodic or on transition / reason)
            current_log_summary = f"{decision['mode']}|{decision['switch_state']}|{assessment.is_dark}|{person_present}"
            if cycle % 10 == 0 or current_log_summary != last_log_state:
                last_log_state = current_log_summary
                pres_str = f" | 🚶 PERSON ({person_secs_ago:.0f}s)" if person_present else ""
                print(
                    f"[{time.strftime('%X')}] [{decision['mode']}] Luma: {assessment.smoothed_luma:.3f} "
                    f"(Amb: {decision['ambient_luma']:.3f}) | Dark: {assessment.is_dark} | "
                    f"Switch: {decision['switch_state'].upper()}{pres_str} | {decision['reason']}"
                )

            elapsed = time.time() - start_t
            sleep_time = max(0.1, self.poll_interval - elapsed)
            time.sleep(sleep_time)

        self.mqtt.disconnect()
        print("Service cleanly exited.")


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    service = StaircaseAutomationService(config_file)
    service.run()
