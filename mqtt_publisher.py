"""MQTT discovery and telemetry publisher for the staircase automation.

Publishes one retained discovery config per sensor so Home Assistant creates the
entities automatically, then a single JSON state message per poll cycle. Per-camera
luma is exposed as flat keys (``luma_demoa``) so the discovery templates stay
trivial and survive cameras being added to the config.
"""

import json
import re
import time
from typing import Any, Dict, Optional

import paho.mqtt.client as mqtt

DEVICE_ID = "vail_staircase_light_automation"
DEVICE_NAME = "VAIL Staircase Light Automation"


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


class MQTTPublisher:
    def __init__(
        self,
        broker: str,
        port: int,
        username: str,
        password: str,
        discovery_prefix: str = "homeassistant",
        state_prefix: str = "vail/staircase_automation",
        version: str = "2.2.0",
    ):
        self.broker = broker
        self.port = port
        self.discovery_prefix = discovery_prefix
        self.state_prefix = state_prefix
        self.version = version
        try:
            self.client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=DEVICE_ID,
                clean_session=True,
            )
        except AttributeError:  # paho-mqtt 1.x
            self.client = mqtt.Client(client_id=DEVICE_ID, clean_session=True)
        if username and password:
            self.client.username_pw_set(username, password)
        self.connected = False
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

    def _on_connect(self, client, userdata, flags, rc, properties=None) -> None:
        # paho v1 passes an int rc, v2 a ReasonCode object.
        self.connected = bool(getattr(rc, "is_failure", False) is False and (
            getattr(rc, "value", rc) == 0
        ))

    def _on_disconnect(self, client, userdata, *args) -> None:
        # Broker restarts and network drops flip this, which lets main reconnect and
        # republish discovery instead of believing the link is still up forever.
        self.connected = False

    # ------------------------------------------------------------ connection

    def connect(self) -> bool:
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
            time.sleep(0.3)
            self.connected = bool(self.client.is_connected())
            if self.connected:
                print(f"[MQTT] Connected to {self.broker}:{self.port}")
            else:
                print("[MQTT] Broker did not accept the connection (check credentials)")
        except Exception as exc:
            print(f"[MQTT] Connection error: {exc}")
            self.connected = False
        return self.connected

    def disconnect(self) -> None:
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False

    # ------------------------------------------------------------- discovery

    def publish_discovery(self, cameras: Optional[Dict[str, str]] = None) -> None:
        """Announce all entities; ``cameras`` maps camera_id -> friendly name."""
        if not self.connected:
            return

        device_info = {
            "identifiers": [DEVICE_ID],
            "name": DEVICE_NAME,
            "model": "Multi-camera adaptive staircase controller",
            "manufacturer": "VAIL",
            "sw_version": self.version,
        }

        sensors = [
            ("sensor", "staircase_light_mode", "Staircase Light Mode",
             "{{ value_json.mode }}", "mdi:theme-light-dark", None),
            ("sensor", "entrance_light_mode", "Entrance Light Mode",
             "{{ value_json.entrance_mode }}", "mdi:door-open", None),
            ("sensor", "staircase_light_index", "Staircase Light Index",
             "{{ value_json.light_index }}", "mdi:brightness-6", None),
            ("sensor", "staircase_mean_luma", "Staircase Mean Luma",
             "{{ value_json.luma }}", "mdi:camera-metering-spot", None),
            ("sensor", "staircase_outdoor_brightness", "Staircase Outdoor Brightness",
             "{{ value_json.outdoor_brightness }}", "mdi:white-balance-sunny", None),
            ("sensor", "staircase_ml_prediction", "Staircase ML Prediction",
             "{{ value_json.ml_prediction }}", "mdi:brain", None),
            ("sensor", "staircase_ml_confidence", "Staircase ML Confidence",
             "{{ value_json.ml_confidence }}", "mdi:percent", None),
            ("binary_sensor", "staircase_person_any", "Staircase Person Detected",
             "{{ 'ON' if value_json.person_present else 'OFF' }}",
             "mdi:motion-sensor", "occupancy"),
            # No device_class: ON means "dark", and HA's "light" class would render
            # that as "light detected".
            ("binary_sensor", "staircase_camera_dark", "Staircase Camera Dark",
             "{{ 'ON' if value_json.is_dark else 'OFF' }}",
             "mdi:weather-night", None),
            ("binary_sensor", "staircase_overhead_occlusion", "Staircase Overhead Sun Occlusion",
             "{{ 'ON' if value_json.is_occluded else 'OFF' }}",
             "mdi:weather-sunny-alert", None),
            ("binary_sensor", "staircase_light_fault", "Staircase Light Fault",
             "{{ 'ON' if value_json.fault_detected else 'OFF' }}",
             "mdi:alert-octagon", "problem"),
        ]

        for component, object_id, name, template, icon, device_class in sensors:
            self._publish_sensor_config(
                component=component,
                object_id=object_id,
                name=name,
                value_template=template,
                icon=icon,
                device=device_info,
                device_class=device_class,
            )

        for camera_id, camera_name in (cameras or {}).items():
            camera_slug = slug(camera_id)
            self._publish_sensor_config(
                component="sensor",
                object_id=f"staircase_{camera_slug}_luma",
                name=f"{camera_name} Luma",
                value_template=f"{{{{ value_json.luma_{camera_slug} }}}}",
                icon="mdi:brightness-5",
                device=device_info,
            )

    def _publish_sensor_config(
        self,
        component: str,
        object_id: str,
        name: str,
        value_template: str,
        icon: str,
        device: dict,
        device_class: Optional[str] = None,
        unit_of_measurement: Optional[str] = None,
    ) -> None:
        config_topic = f"{self.discovery_prefix}/{component}/{DEVICE_ID}/{object_id}/config"
        payload = {
            "name": name,
            "unique_id": f"vail_staircase_{object_id}",
            "state_topic": f"{self.state_prefix}/state",
            "value_template": value_template,
            "icon": icon,
            "device": device,
        }
        if device_class:
            payload["device_class"] = device_class
        if unit_of_measurement:
            payload["unit_of_measurement"] = unit_of_measurement
        self.client.publish(config_topic, json.dumps(payload), retain=True)

    # ----------------------------------------------------------------- state

    def publish_state(self, state_dict: Dict[str, Any]) -> None:
        if not self.connected:
            return
        try:
            payload = json.dumps(state_dict, default=str)
        except (TypeError, ValueError) as exc:
            print(f"[MQTT] Failed to serialise state: {exc}")
            return
        self.client.publish(f"{self.state_prefix}/state", payload, retain=False)

    @staticmethod
    def camera_telemetry(
        cameras: Dict[str, Any], predictions: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Flatten camera assessments/predictions into MQTT-friendly keys + nested copy."""
        flat: Dict[str, Any] = {}
        nested: Dict[str, Any] = {}
        for camera_id, assessment in cameras.items():
            if assessment is None:
                continue
            data = assessment.as_dict() if hasattr(assessment, "as_dict") else dict(assessment)
            prediction = (predictions or {}).get(camera_id)
            if prediction is not None:
                data["prediction"] = (
                    prediction.as_dict() if hasattr(prediction, "as_dict") else prediction
                )
            nested[camera_id] = data
            camera_slug = slug(camera_id)
            flat[f"luma_{camera_slug}"] = data.get("luma", 0.0)
            flat[f"ambient_{camera_slug}"] = data.get("ambient_luma", 0.0)
            if prediction is not None:
                label = getattr(prediction, "label", None)
                flat[f"prediction_{camera_slug}"] = label
        return {"flat": flat, "nested": nested}
