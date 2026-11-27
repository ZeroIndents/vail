"""MQTT Discovery and state publisher for Staircase Light Automation."""

import json
import time
import paho.mqtt.client as mqtt
from typing import Dict, Any


class MQTTPublisher:
    def __init__(
        self,
        broker: str,
        port: int,
        username: str,
        password: str,
        discovery_prefix: str = "homeassistant",
        state_prefix: str = "vail/staircase_automation",
    ):
        self.broker = broker
        self.port = port
        self.discovery_prefix = discovery_prefix
        self.state_prefix = state_prefix
        self.client = mqtt.Client(client_id="vail_staircase_automation", clean_session=True)
        if username and password:
            self.client.username_pw_set(username, password)
        self.connected = False

    def connect(self):
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
            self.connected = True
            time.sleep(0.5)
        except Exception as e:
            print(f"MQTT connection error: {e}")
            self.connected = False

    def disconnect(self):
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()

    def publish_discovery(self):
        if not self.connected:
            return

        device_info = {
            "identifiers": ["vail_staircase_light_automation"],
            "name": "VAIL Staircase Light Automation",
            "model": "Second Stair Camera (DemoB) ML Control",
            "manufacturer": "VAIL",
            "sw_version": "2.1.0",
        }

        # 1. Staircase Mode
        self._publish_sensor_config(
            component="sensor",
            object_id="staircase_light_mode",
            name="Staircase Light Mode",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ value_json.mode }}",
            icon="mdi:theme-light-dark",
            device=device_info,
        )

        # 2. Staircase Light Index
        self._publish_sensor_config(
            component="sensor",
            object_id="staircase_light_index",
            name="Staircase Light Index",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ value_json.light_index }}",
            icon="mdi:brightness-6",
            device=device_info,
        )

        # 3. Staircase Luma
        self._publish_sensor_config(
            component="sensor",
            object_id="staircase_mean_luma",
            name="Staircase Mean Luma",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ value_json.luma }}",
            icon="mdi:camera-metering-spot",
            device=device_info,
        )

        # 4. Staircase Dark Binary Sensor
        self._publish_sensor_config(
            component="binary_sensor",
            object_id="staircase_camera_dark",
            name="Staircase Camera Dark",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ 'ON' if value_json.is_dark else 'OFF' }}",
            device_class="light",
            icon="mdi:weather-night",
            device=device_info,
        )

        # 5. Person Detected on Stairs
        self._publish_sensor_config(
            component="binary_sensor",
            object_id="staircase_person_detected",
            name="Staircase Person Detected",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ 'ON' if value_json.person_present else 'OFF' }}",
            device_class="occupancy",
            icon="mdi:motion-sensor",
            device=device_info,
        )

        # 6. Overhead Occlusion
        self._publish_sensor_config(
            component="binary_sensor",
            object_id="staircase_overhead_occlusion",
            name="Staircase Overhead Sun Occlusion",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ 'ON' if value_json.is_occluded else 'OFF' }}",
            icon="mdi:weather-sunny-alert",
            device=device_info,
        )

        # 7. Model D Fault Detection
        self._publish_sensor_config(
            component="binary_sensor",
            object_id="staircase_light_fault",
            name="Staircase Light Fault",
            state_topic=f"{self.state_prefix}/state",
            value_template="{{ 'ON' if value_json.fault_detected else 'OFF' }}",
            device_class="problem",
            icon="mdi:alert-octagon",
            device=device_info,
        )

    def _publish_sensor_config(
        self,
        component: str,
        object_id: str,
        name: str,
        state_topic: str,
        value_template: str,
        icon: str,
        device: dict,
        device_class: str = None,
        unit_of_measurement: str = None,
    ):
        config_topic = f"{self.discovery_prefix}/{component}/vail_staircase_automation/{object_id}/config"
        payload = {
            "name": name,
            "unique_id": f"vail_staircase_{object_id}",
            "state_topic": state_topic,
            "value_template": value_template,
            "icon": icon,
            "device": device,
        }
        if device_class:
            payload["device_class"] = device_class
        if unit_of_measurement:
            payload["unit_of_measurement"] = unit_of_measurement
        self.client.publish(config_topic, json.dumps(payload), retain=True)

    def publish_state(self, state_dict: Dict[str, Any]):
        if not self.connected:
            return
        payload = json.dumps(state_dict)
        self.client.publish(f"{self.state_prefix}/state", payload, retain=False)
