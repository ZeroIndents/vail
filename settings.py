"""Typed configuration loader. Fails fast at startup on missing or malformed values."""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

from stair_path import Route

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
    very_dark_threshold: float = 0.09
    dark_threshold: float = 0.18
    slightly_bright_threshold: float = 0.24
    bright_threshold: float = 0.30
    initial_bulb_gain: float = 0.14
    detect_size: Optional[Tuple[int, int]] = None
    person_box: Optional[Tuple[float, float, float, float]] = None
    doorway_polygon: Optional[Polygon] = None


@dataclass
class EntranceCamera:
    camera_id: str
    detect_size: Tuple[int, int]
    person_box: Tuple[float, float, float, float]
    light_polygon: Polygon
    very_dark_threshold: float
    dark_threshold: float
    slightly_bright_threshold: float
    bright_threshold: float
    initial_bulb_gain: float = 0.0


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

    routes: List[Route] = field(default_factory=list)
    entrance_camera: Optional[EntranceCamera] = None
    staircase_upper_entity: str = ""
    staircase_upper_name: str = ""
    staircase_lower_cameras: List[str] = field(default_factory=list)
    staircase_upper_cameras: List[str] = field(default_factory=list)

    loop_seconds: float = 2.0
    occupancy_hold_seconds: float = 0.0
    daytime_dark_occupancy: bool = False
    darkness_or_person_only: bool = False
    absolute_dark_sun_elevation: float = -6.0
    absolute_dark_sky_luma: float = 0.03
    absolute_dark_ground_luma: float = 0.02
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


def _size(raw):
    size = tuple(map(int, raw.get("detect_size", [])))
    if len(size) != 2 or min(size) <= 0:
        raise ConfigError("Invalid detect_size")
    return size


def _box(value):
    box = tuple(map(float, value))
    if not (len(box) == 4 and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ConfigError("Invalid person_box or path rectangle")
    return box


def _person_region(raw):
    return _size(raw), _box(raw.get("person_box", []))


def _thresholds(raw, where, default_bright=0.30):
    # Older two-threshold configurations used the bright boundary as recovery.
    try:
        dark = float(raw.get("dark_threshold", 0.18))
        bright = float(raw.get("bright_threshold", default_bright))
        very_dark = float(raw.get("very_dark_threshold", dark / 2))
        slightly = float(raw.get("slightly_bright_threshold", (dark + bright) / 2))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: expected numeric light thresholds") from exc
    if not 0 < very_dark < dark < slightly < bright <= 1:
        raise ConfigError(f"{where}: need 0 < very_dark < dark < slightly_bright < bright <= 1")
    return dict(very_dark_threshold=very_dark, dark_threshold=dark,
                slightly_bright_threshold=slightly, bright_threshold=bright)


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
        size = _size(cam) if "detect_size" in cam or "person_box" in cam else None
        box = _box(cam["person_box"]) if "person_box" in cam else None
        settings = CameraSettings(
            camera_id=str(cam.get("source", cam_id)),
            name=str(cam.get("name", cam_id)),
            stair_polygon=_polygon(cam.get("stair_polygon"), f"cameras.{cam_id}.stair_polygon"),
            zone_polygon=_polygon(cam.get("zone_polygon"), f"cameras.{cam_id}.zone_polygon"),
            zone=str(cam.get("zone") or f"stairs_{str(cam_id).lower()}"),
            **_thresholds(cam, f"cameras.{cam_id}"),
            doorway_polygon=(_polygon(cam["doorway_polygon"], f"cameras.{cam_id}.doorway_polygon")
                             if "doorway_polygon" in cam else None),
            detect_size=size, person_box=box,
            initial_bulb_gain=float(cam.get("initial_bulb_gain", 0.14)),
        )
        cameras[str(cam_id)] = settings
    if not cameras:
        raise ConfigError("cameras: at least one enabled camera is required")
    sources = {}
    for c in cameras.values():
        if sources.setdefault(c.camera_id, c.zone) != c.zone:
            raise ConfigError("Views of one Frigate camera must use the same zone")
    for source in sources:
        if sum(c.camera_id == source and c.person_box is None for c in cameras.values()) != 1:
            raise ConfigError(f"{source}: expected one default view without a person_box")
    zones = list(sources.values())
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

    stair = sw.get("staircase_lower") or sw.get("staircase") or {}
    stair_upper = sw.get("staircase_upper") or {}
    entrance = sw.get("entrance") or {}
    rule = str(entrance.get("rule", "night_only"))
    if rule not in ("ambient_person", "night_only", "follow_staircase", "dark_or_person"):
        raise ConfigError(f"switches.entrance.rule: unknown rule {rule!r}")
    if not stair.get("entity_id"):
        raise ConfigError("switches.staircase.entity_id (or switches.staircase_lower.entity_id) is required")

    all_cams = list(cameras.keys())
    lower_cams = [str(c) for c in (stair.get("cameras") or all_cams)]
    upper_cams = [str(c) for c in (stair_upper.get("cameras") or all_cams)] if stair_upper.get("entity_id") else []
    if set(lower_cams) & set(upper_cams):
        raise ConfigError("Assign each staircase view to only one switch")
    for c in lower_cams + upper_cams:
        if c not in cameras:
            raise ConfigError(f"switches: unknown camera {c!r}")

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

    entry = section("entrance_camera")
    entrance_camera = None
    if entry:
        camera_id = str(entry.get("camera_id", ""))
        size, box = _person_region(entry)
        if not camera_id or camera_id in sources or camera_id in cameras:
            raise ConfigError("entrance_camera requires a separate camera_id")
        entrance_camera = EntranceCamera(
            camera_id, size, box, _polygon(entry.get("light_polygon"), "entrance_camera.light_polygon"),
            **_thresholds(entry, "entrance_camera", 0.40),
            initial_bulb_gain=num(entry, "initial_bulb_gain", 0.0))
    if rule == "ambient_person" and entrance.get("entity_id") and not entrance_camera:
        raise ConfigError("ambient_person requires entrance_camera")

    routes = []
    sized = {c.camera_id for c in cameras.values() if c.detect_size}
    for r in raw.get("routes", []):
        if (not isinstance(r, dict) or r.get("camera") not in sized
                or r.get("target") not in lower_cams + upper_cams
                or r.get("direction") not in ("up", "down")):
            raise ConfigError("routes require a camera with detect_size, stair target and direction")
        routes.append(Route(r["camera"], _box(r.get("start", [])), _box(r.get("approach", [])),
                            r["target"], r["direction"]))

    return Settings(
        routes=routes,
        entrance_camera=entrance_camera,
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
        staircase_upper_entity=str(stair_upper.get("entity_id", "")),
        staircase_upper_name=str(stair_upper.get("name", "Building Lights (Upper)")),
        staircase_lower_cameras=lower_cams,
        staircase_upper_cameras=upper_cams,
        entrance_entity=str(entrance.get("entity_id", "")),
        entrance_name=str(entrance.get("name", "Entrance Lights")),
        entrance_rule=rule,
        evening_on_min=_hhmm(sc.get("evening_on", "18:00"), "schedule.evening_on"),
        morning_off_min=_hhmm(sc.get("morning_off", "06:00"), "schedule.morning_off"),
        loop_seconds=num(po, "loop_seconds", 2.0, 0.2),
        occupancy_hold_seconds=num(po, "occupancy_hold_seconds", 0),
        daytime_dark_occupancy=po.get("daytime_dark_occupancy") is True,
        darkness_or_person_only=po.get("darkness_or_person_only") is True,
        absolute_dark_sun_elevation=float(po.get("absolute_dark_sun_elevation", -6.0)),
        absolute_dark_sky_luma=num(po, "absolute_dark_sky_luma", 0.03),
        absolute_dark_ground_luma=num(po, "absolute_dark_ground_luma", 0.02),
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
