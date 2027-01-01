"""MQTT discovery + state for Home Assistant (trimmed from the old mqtt_publisher.py).

Uses ``connect_async`` + ``loop_start``, so paho reconnects by itself. Discovery is
republished on every (re)connect. Entities of the old v2 daemon that no longer exist
are removed by publishing empty retained configs.
"""

import json
from typing import Any, Dict

import paho.mqtt.client as mqtt

from settings import slug

DEVICE_ID = "vail_staircase_light_automation"
DEVICE_NAME = "VAIL Staircase Light Automation"
VERSION = "3.0.0"

RETIRED = [
    ("sensor", "staircase_light_index"),
    ("sensor", "staircase_mean_luma"),
    ("sensor", "staircase_outdoor_brightness"),
    ("sensor", "staircase_ml_prediction"),
    ("sensor", "staircase_ml_confidence"),
    ("binary_sensor", "staircase_overhead_occlusion"),
]


class Telemetry:
    def __init__(self, broker: str, port: int, username: str, password: str,
                 discovery_prefix: str, state_prefix: str, cameras: Dict[str, str]):
        self.discovery_prefix = discovery_prefix
        self.state_topic = f"{state_prefix}/state"
        self.availability_topic = f"{state_prefix}/availability"
        self.cameras = cameras
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=DEVICE_ID,
                                  clean_session=True)
        if username:
            self.client.username_pw_set(username, password)
        # HA marks every entity unavailable if the daemon dies (broker publishes the will).
        self.client.will_set(self.availability_topic, "offline", retain=True)
        self.client.on_connect = self._on_connect
        self.client.reconnect_delay_set(min_delay=1, max_delay=60)
        self.client.connect_async(broker, port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        try:
            self.client.publish(self.availability_topic, "offline", retain=True).wait_for_publish(2)
        except Exception:
            pass
        self.client.loop_stop()
        try:
            self.client.disconnect()
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if getattr(reason_code, "is_failure", False):
            print(f"[telemetry] MQTT connect refused: {reason_code}")
            return
        print("[telemetry] MQTT connected; publishing discovery")
        self._publish_discovery()
        self.client.publish(self.availability_topic, "online", retain=True)

    def _config(self, component: str, object_id: str, name: str, template: str, icon: str,
                device_class: str = "", unit: str = "") -> None:
        device = {"identifiers": [DEVICE_ID], "name": DEVICE_NAME,
                  "model": "Event-driven staircase controller", "manufacturer": "VAIL",
                  "sw_version": VERSION}
        payload = {"name": name, "unique_id": f"vail_staircase_{object_id}",
                   "state_topic": self.state_topic, "value_template": template,
                   "icon": icon, "device": device,
                   "availability_topic": self.availability_topic}
        if device_class:
            payload["device_class"] = device_class
        if unit:
            payload["unit_of_measurement"] = unit
        self.client.publish(f"{self.discovery_prefix}/{component}/{DEVICE_ID}/{object_id}/config",
                            json.dumps(payload), retain=True)

    def _publish_discovery(self) -> None:
        for component, object_id in RETIRED:
            self.client.publish(f"{self.discovery_prefix}/{component}/{DEVICE_ID}/{object_id}/config",
                                "", retain=True)
        self._config("sensor", "staircase_light_mode", "Staircase Light Mode",
                     "{{ value_json.mode }}", "mdi:theme-light-dark")
        self._config("sensor", "staircase_light_reason", "Staircase Light Reason",
                     "{{ value_json.reason[:250] }}", "mdi:text")
        self._config("sensor", "entrance_light_mode", "Entrance Light Mode",
                     "{{ value_json.entrance_desired }}", "mdi:door-open")
        self._config("binary_sensor", "staircase_person_any", "Staircase Person Detected",
                     "{{ 'ON' if value_json.occupied_now else 'OFF' }}",
                     "mdi:motion-sensor", "occupancy")
        self._config("binary_sensor", "staircase_detector_ok", "Staircase Person Detector OK",
                     "{{ 'OFF' if value_json.presence_known else 'ON' }}",
                     "mdi:cctv", "problem")
        self._config("sensor", "staircase_presence_source", "Staircase Presence Source",
                     "{{ value_json.presence_source }}", "mdi:access-point")
        self._config("binary_sensor", "staircase_camera_dark", "Staircase Camera Dark",
                     "{{ 'ON' if 'DARK' in value_json.levels.values() or "
                     "'VERY_DARK' in value_json.levels.values() else 'OFF' }}", "mdi:weather-night")
        self._config("binary_sensor", "staircase_light_fault", "Staircase Light Fault",
                     "{{ 'ON' if value_json.fault else 'OFF' }}", "mdi:alert-octagon", "problem")
        for cam_id, cam_name in self.cameras.items():
            s = slug(cam_id)
            self._config("sensor", f"staircase_{s}_level", f"{cam_name} Light Level",
                         f"{{{{ value_json.levels['{cam_id}'] }}}}", "mdi:brightness-6")
            self._config("sensor", f"staircase_{s}_luma", f"{cam_name} Luma",
                         f"{{{{ value_json.luma_{s} }}}}", "mdi:brightness-5")
            self._config("sensor", f"staircase_{s}_ambient", f"{cam_name} Ambient (lights off)",
                         f"{{{{ value_json.ambient_{s} }}}}", "mdi:white-balance-sunny")
            self._config("sensor", f"staircase_{s}_model_mae", f"{cam_name} Ambient Model MAE",
                         f"{{{{ value_json.model_mae_{s} }}}}", "mdi:brain")

    def publish(self, state: Dict[str, Any]) -> None:
        if not self.client.is_connected():
            return
        try:
            self.client.publish(self.state_topic, json.dumps(state, default=str))
        except Exception as exc:
            print(f"[telemetry] publish failed: {exc}")
