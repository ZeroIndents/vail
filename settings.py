"""Typed configuration loader. Fails fast at startup on missing or malformed values."""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import yaml

Polygon = List[Tuple[float, float]]


class ConfigError(ValueError):
    pass


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _polygon(value, where: str) -> Polygon:
    if not isinstance(value, list) or len(value) < 3:
        raise ConfigError(f"{where}: polygon needs at least 3 [x, y] points")
    points = []
    for point in value:
        if not (isinstance(point, (list, tuple)) and len(point) == 2):
            raise ConfigError(f"{where}: bad point {point!r}")
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ConfigError(f"{where}: point {point!r} outside 0..1")
        points.append((x, y))
    return points


def _hhmm(value: str, where: str) -> int:
    try:
        hours, minutes = str(value).split(":")
        total = int(hours) * 60 + int(minutes)
    except (ValueError, AttributeError) as exc:
        raise ConfigError(f"{where}: expected HH:MM, got {value!r}") from exc
    if not 0 <= total < 24 * 60:
        raise ConfigError(f"{where}: {value!r} out of range")
    return total


@dataclass
class CameraSettings:
    camera_id: str
    name: str
    stair_polygon: Polygon
    zone_polygon: Polygon
    zone: str = ""
    dark_threshold: float = 0.18
    bright_threshold: float = 0.30
    initial_bulb_gain: float = 0.14


@dataclass
class Settings:
    frigate_url: str
    frigate_timeout: float
    snapshot_height: int
    frigate_prefix: str
    min_person_score: float
    reconcile_seconds: float

    ha_url: str
    ha_token: str
    sun_entity: str
    solar_entity: str
    ha_poll_seconds: float

    mqtt_enabled: bool
    mqtt_broker: str
    mqtt_port: int
    mqtt_username: str
    mqtt_password: str
    discovery_prefix: str
    state_prefix: str

    outdoor_camera: str
    outdoor_sky: Polygon
    outdoor_ground: Polygon

    cameras: Dict[str, CameraSettings]

    staircase_entity: str
    staircase_name: str
    entrance_entity: str
    entrance_name: str
    entrance_rule: str

    evening_on_min: int
    morning_off_min: int

    loop_seconds: float = 2.0
    occupancy_hold_seconds: float = 120.0
    daytime_dark_occupancy: bool = False
    dark_dwell_seconds: float = 20.0
    bright_dwell_seconds: float = 180.0
    min_on_seconds: float = 60.0
    manual_override_seconds: float = 600.0
    command_cooldown_seconds: float = 5.0
    verify_seconds: float = 15.0
    state_refresh_seconds: float = 5.0

    data_dir: str = "data"
    retrain_hour: int = 2
    min_training_samples: int = 500
    max_mae: float = 0.04
    sample_interval_seconds: float = 10.0
    retention_days: float = 120.0
    quantile: float = 0.2

    extra: Dict[str, object] = field(default_factory=dict)


def _read_secrets(base_dir: str) -> dict:
    path = os.path.join(base_dir, "secrets.yaml")
    if not os.path.exists(path):
        return {}
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def _read_token(cfg_token: str, base_dir: str) -> str:
    token = os.environ.get("HA_TOKEN", "").strip()
    if token:
        return token
    secrets_path = os.path.join(base_dir, "secrets.yaml")
    if os.path.exists(secrets_path):
        with open(secrets_path) as handle:
            secrets = yaml.safe_load(handle) or {}
        token = str(secrets.get("ha_token", "")).strip()
        if token:
            return token
    return str(cfg_token or "").strip()


def load(path: str) -> Settings:
    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}
    base_dir = os.path.dirname(os.path.abspath(path))

    def section(name: str) -> dict:
        value = raw.get(name) or {}
        if not isinstance(value, dict):
            raise ConfigError(f"{name}: expected a mapping")
        return value

    fr, ha, mq = section("frigate"), section("home_assistant"), section("mqtt")
    od, sw, sc = section("outdoor_reference"), section("switches"), section("schedule")
    po, ml = section("policy"), section("ml")

    secrets = _read_secrets(base_dir)
    cameras: Dict[str, CameraSettings] = {}
    for cam_id, cam in (raw.get("cameras") or {}).items():
        cam = cam or {}
        if cam.get("enabled", True) is False:
            continue
        settings = CameraSettings(
            camera_id=str(cam_id),
            name=str(cam.get("name", cam_id)),
            stair_polygon=_polygon(cam.get("stair_polygon"), f"cameras.{cam_id}.stair_polygon"),
            zone_polygon=_polygon(cam.get("zone_polygon"), f"cameras.{cam_id}.zone_polygon"),
            zone=str(cam.get("zone") or f"stairs_{str(cam_id).lower()}"),
            dark_threshold=float(cam.get("dark_threshold", 0.18)),
            bright_threshold=float(cam.get("bright_threshold", 0.30)),
            initial_bulb_gain=float(cam.get("initial_bulb_gain", 0.14)),
        )
        if not 0.0 < settings.dark_threshold < settings.bright_threshold <= 1.0:
            raise ConfigError(
                f"cameras.{cam_id}: need 0 < dark_threshold < bright_threshold <= 1"
            )
        cameras[str(cam_id)] = settings
    if not cameras:
        raise ConfigError("cameras: at least one enabled camera is required")
    zones = [c.zone for c in cameras.values()]
    if len(set(zones)) != len(zones):
        raise ConfigError(f"cameras: Frigate zone names must be unique, got {zones}")
    if not str(ha.get("url", "")).strip():
        raise ConfigError("home_assistant.url is required")
    if mq.get("enabled", True) and str(mq.get("username", "")).strip() == "frigate" \
            and not secrets.get("mqtt_username"):
        raise ConfigError(
            "mqtt: do not log in as 'frigate'. The broker treats the username as the client "
            "id, so this daemon would kick Frigate off MQTT. Create a separate login and put "
            "mqtt_username / mqtt_password in secrets.yaml, or set mqtt.enabled: false.")
    if mq.get("enabled", True) and not str(mq.get("broker", "")).strip():
        raise ConfigError("mqtt.broker is required")

    token = _read_token(ha.get("token", ""), base_dir)
    if not token:
        raise ConfigError("Home Assistant token missing: set $HA_TOKEN or secrets.yaml")

    stair, entrance = sw.get("staircase") or {}, sw.get("entrance") or {}
    rule = str(entrance.get("rule", "night_only"))
    if rule not in ("night_only", "follow_staircase"):
        raise ConfigError(f"switches.entrance.rule: unknown rule {rule!r}")
    if not stair.get("entity_id"):
        raise ConfigError("switches.staircase.entity_id is required")

    def num(sec: dict, key: str, default: float, minimum: float = 0.0) -> float:
        try:
            value = float(sec.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{key}: expected a number") from exc
        if value < minimum:
            raise ConfigError(f"{key}: must be >= {minimum}")
        return value

    score = num(fr, "min_person_score", 0.55)
    quantile = num(ml, "quantile", 0.2, 0.01)
    if score > 1.0:
        raise ConfigError("frigate.min_person_score must be <= 1")
    if quantile >= 0.5:
        raise ConfigError("ml.quantile must be below 0.5 (a low, conservative quantile)")

    return Settings(
        frigate_url=str(fr.get("api_url", "http://127.0.0.1:5000")).rstrip("/"),
        frigate_timeout=num(fr, "timeout_seconds", 2.0, 0.1),
        snapshot_height=int(num(fr, "snapshot_height", 160, 32)),
        frigate_prefix=str(fr.get("mqtt_topic_prefix", "frigate")),
        min_person_score=score,
        reconcile_seconds=num(fr, "reconcile_seconds", 15, 1),
        ha_url=str(ha.get("url", "")).rstrip("/"),
        ha_token=token,
        sun_entity=str(ha.get("sun_entity", "sun.sun")),
        solar_entity=str(ha.get("solar_entity", "")),
        ha_poll_seconds=num(ha, "poll_seconds", 30, 1),
        mqtt_enabled=bool(mq.get("enabled", True)),
        mqtt_broker=str(mq.get("broker", "")),
        mqtt_port=int(num(mq, "port", 1883, 1)),
        # Credentials may live in secrets.yaml (mqtt_username / mqtt_password).
        mqtt_username=str(secrets.get("mqtt_username") or mq.get("username", "")),
        mqtt_password=str(secrets.get("mqtt_password") or mq.get("password", "")),
        discovery_prefix=str(mq.get("discovery_prefix", "homeassistant")),
        state_prefix=str(mq.get("state_topic_prefix", "vail/staircase_automation")),
        outdoor_camera=str(od.get("camera_id", "")),
        outdoor_sky=_polygon(od.get("sky_polygon", [[0, 0], [1, 0], [1, 0.5], [0, 0.5]]), "outdoor.sky"),
        outdoor_ground=_polygon(od.get("ground_polygon", [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]), "outdoor.ground"),
        cameras=cameras,
        staircase_entity=str(stair["entity_id"]),
        staircase_name=str(stair.get("name", "Staircase Lights")),
        entrance_entity=str(entrance.get("entity_id", "")),
        entrance_name=str(entrance.get("name", "Entrance Lights")),
        entrance_rule=rule,
        evening_on_min=_hhmm(sc.get("evening_on", "17:30"), "schedule.evening_on"),
        morning_off_min=_hhmm(sc.get("morning_off", "06:15"), "schedule.morning_off"),
        loop_seconds=num(po, "loop_seconds", 2.0, 0.2),
        occupancy_hold_seconds=num(po, "occupancy_hold_seconds", 120),
        daytime_dark_occupancy=po.get("daytime_dark_occupancy") is True,
        dark_dwell_seconds=num(po, "dark_dwell_seconds", 20),
        bright_dwell_seconds=num(po, "bright_dwell_seconds", 180),
        min_on_seconds=num(po, "min_on_seconds", 60),
        manual_override_seconds=num(po, "manual_override_seconds", 600),
        command_cooldown_seconds=num(po, "command_cooldown_seconds", 5),
        verify_seconds=num(po, "verify_seconds", 15, 1),
        state_refresh_seconds=num(po, "state_refresh_seconds", 5, 1),
        data_dir=os.path.join(base_dir, str(ml.get("data_dir", "data"))),
        retrain_hour=int(num(ml, "retrain_hour", 2)) % 24,
        min_training_samples=int(num(ml, "min_training_samples", 500, 10)),
        max_mae=num(ml, "max_mae", 0.04, 0.001),
        sample_interval_seconds=num(ml, "sample_interval_seconds", 10, 1),
        retention_days=num(ml, "retention_days", 120, 1),
        quantile=quantile,
    )
