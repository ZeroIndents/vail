"""Person presence on the staircase, pushed by Frigate over WebSocket or MQTT.

Sources, in order of trust:

1. ``frigate/events`` (new / update / end). A tracked object counts when it is a
   ``person``, has been confirmed by Frigate (``false_positive`` is false), scores at
   least ``min_score`` and its ``current_zones`` contains the camera's stairs zone.
   With MQTT disabled, the Frigate WebSocket feeds the same event handler.
2. ``frigate/<zone>/person``: Frigate's live count of people in the zone. This is a
   redundant signal that still works if one events message is lost.
3. The REST events list (``limit=10``, never ``in_progress=1``, which hangs on Frigate
   0.18). It reconciles every ``reconcile_seconds`` while MQTT is healthy and becomes
   the primary source, polled every 2 s, whenever it is not. Frigate's own MQTT link
   can be down while its API is up; that happened on 2026-12-04.

Health: presence is *known* while MQTT is healthy or a REST poll succeeded within
``REST_FRESH_SECONDS``. Otherwise ``snapshot().known`` is false, and the controller
must treat that as "maybe occupied", never as "empty".

Callbacks run on the paho network thread. All state is guarded by one lock, and
``wake`` (a ``threading.Event``) is set whenever presence changes, so the main loop
reacts at once instead of on its next 2 s tick.
"""

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from urllib.parse import urlsplit

import requests
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

try:
    import paho.mqtt.client as mqtt
except ImportError:  # tests construct the tracker without a broker
    mqtt = None

STALE_OBJECT_SECONDS = 30 * 60   # active object with no update for this long is dropped
NEVER = float("inf")
MQTT_SILENCE_SECONDS = 75.0   # Frigate publishes stats every 60 s; silence => its link is down
REST_LIMIT = 50
REST_FRESH_SECONDS = 10.0   # REST fallback counts as healthy this long after a good poll
LOGGER = logging.getLogger(__name__)


@dataclass
class CameraPresence:
    active_ids: Dict[str, float] = field(default_factory=dict)  # id -> last update time
    stream_ids: set[str] = field(default_factory=set)
    websocket_outside: Dict[str, float] = field(default_factory=dict)
    zone_count: int = 0
    zone_count_at: float = 0.0
    last_seen: float = 0.0       # last time a qualifying person was observed

    def occupied(self) -> bool:
        return bool(self.active_ids) or self.zone_count > 0


@dataclass
class PresenceSnapshot:
    known: bool                       # False => detector blind, treat as maybe-occupied
    occupied_now: bool                # someone qualifying is on the stairs right now
    seconds_since_last: float         # since the last qualifying sighting (inf if never)
    cameras_now: List[str]
    reason: str = ""
    detections: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        since = self.seconds_since_last
        return {
            "known": self.known,
            "occupied_now": self.occupied_now,
            "seconds_since_last": None if since == NEVER else round(since, 1),
            "cameras_now": list(self.cameras_now),
            "reason": self.reason,
        }


class PresenceTracker:
    def __init__(
        self,
        camera_zones: Dict[str, str],
        min_score: float = 0.6,
        topic_prefix: str = "frigate",
        frigate_url: str = "",
        timeout: float = 2.0,
        reconcile_seconds: float = 15.0,
        clock: Callable[[], float] = time.time,
    ):
        self.camera_zones = dict(camera_zones)          # camera -> zone name
        self.zone_to_camera = {z: c for c, z in camera_zones.items()}
        self.min_score = float(min_score)
        self.prefix = topic_prefix.rstrip("/")
        self.frigate_url = frigate_url.rstrip("/")
        self.timeout = timeout
        self.reconcile_seconds = float(reconcile_seconds)
        self.clock = clock

        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.cameras: Dict[str, CameraPresence] = {c: CameraPresence() for c in camera_zones}
        self.mqtt_connected = False
        self.frigate_online: Optional[bool] = None    # None until the retained message arrives
        self.events_seen = 0
        self._last_reconcile = 0.0
        self.rest_ok_at = 0.0
        self.last_live_msg = 0.0
        self._session = requests.Session()
        self.client = None
        self._websocket_thread: Optional[threading.Thread] = None
        self._websocket_stop = threading.Event()
        self.websocket_connected = False
        self._detections: deque[dict] = deque(maxlen=256)

    def start_websocket(self) -> None:
        url = urlsplit(self.frigate_url)
        scheme = "wss" if url.scheme == "https" else "ws"
        endpoint = url._replace(scheme=scheme, path=url.path.rstrip("/") + "/ws").geturl()
        self._websocket_stop.clear()
        self._websocket_thread = threading.Thread(
            target=self._listen_websocket, args=(endpoint,), name="frigate-websocket", daemon=True,
        )
        self._websocket_thread.start()

    def _listen_websocket(self, endpoint: str) -> None:
        while not self._websocket_stop.is_set():
            try:
                with connect(endpoint, open_timeout=self.timeout, close_timeout=1) as socket:
                    with self.lock:
                        self.websocket_connected = True
                    LOGGER.info("Connected to Frigate's person event stream")
                    while not self._websocket_stop.is_set():
                        try:
                            message = socket.recv(timeout=0.5)
                        except TimeoutError:
                            continue
                        try:
                            self.handle_websocket_message(message)
                        except (ValueError, TypeError, AttributeError):
                            continue
            except (OSError, WebSocketException):
                if not self._websocket_stop.is_set():
                    LOGGER.info("Frigate event stream unavailable; using REST until it reconnects")
            finally:
                with self.lock:
                    self.websocket_connected = False
                    for cam in self.cameras.values():
                        cam.websocket_outside.clear()
            self._websocket_stop.wait(1.0)

    def handle_websocket_message(self, message: str | bytes) -> None:
        envelope = json.loads(message)
        if envelope.get("topic") != "events":
            return
        payload = envelope.get("payload")
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, dict):
            self.handle_event(payload, source="websocket")

    # ------------------------------------------------------------------ mqtt

    def start(self, broker: str, port: int, username: str = "", password: str = "") -> None:
        if mqtt is None:
            raise RuntimeError("paho-mqtt is not installed")
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"staircase-presence-{int(time.time())}",
            clean_session=True,
        )
        if username:
            client.username_pw_set(username, password)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        # connect_async + loop_start: paho keeps retrying in the background, so a
        # broker that is down at boot is picked up as soon as it comes back.
        client.connect_async(broker, port, keepalive=30)
        client.loop_start()
        self.client = client

    def stop(self) -> None:
        self._websocket_stop.set()
        if self._websocket_thread is not None:
            self._websocket_thread.join(timeout=self.timeout + 2)
        if self.client is not None:
            self.client.loop_stop()
            try:
                self.client.disconnect()
            except Exception:
                pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        ok = not getattr(reason_code, "is_failure", False)
        with self.lock:
            self.mqtt_connected = ok
        if not ok:
            return
        client.subscribe(f"{self.prefix}/available")
        client.subscribe(f"{self.prefix}/events")
        client.subscribe(f"{self.prefix}/stats")
        for zone in self.camera_zones.values():
            client.subscribe(f"{self.prefix}/{zone}/person")
        # Anything that happened while disconnected is unknown: re-sync from REST.
        with self.lock:
            self._last_reconcile = 0.0
        self.wake.set()

    def _on_disconnect(self, client, userdata, *args) -> None:
        with self.lock:
            self.mqtt_connected = False
            for cam in self.cameras.values():
                cam.zone_count = 0         # a missed "0" must not latch occupancy
        self.wake.set()

    def _on_message(self, client, userdata, msg) -> None:
        if not msg.retain:
            with self.lock:
                self.last_live_msg = self.clock()
        try:
            self.handle_message(msg.topic, msg.payload)
        except Exception as exc:  # never let a bad payload kill the network thread
            print(f"[presence] bad message on {msg.topic}: {exc}")

    # ------------------------------------------------------- message parsing

    def handle_message(self, topic: str, payload: bytes) -> None:
        if topic == f"{self.prefix}/available":
            with self.lock:
                self.frigate_online = payload.decode(errors="ignore").strip() == "online"
                if not self.frigate_online:
                    # Frigate restarts drop every tracked object without "end" events.
                    for cam in self.cameras.values():
                        cam.active_ids.clear()
                        cam.stream_ids.clear()
                        cam.zone_count = 0
            self.wake.set()
            return

        if topic == f"{self.prefix}/events":
            self.handle_event(json.loads(payload), source="mqtt")
            return

        parts = topic.split("/")
        if len(parts) == 3 and parts[2] == "person" and parts[1] in self.zone_to_camera:
            try:
                count = int(payload.decode().strip() or 0)
            except ValueError:
                return
            camera = self.zone_to_camera[parts[1]]
            now = self.clock()
            with self.lock:
                cam = self.cameras[camera]
                cam.zone_count = max(0, count)
                cam.zone_count_at = now
                if count > 0:
                    cam.last_seen = now
            self.wake.set()

    def _qualifies(self, obj: dict) -> bool:
        camera = obj.get("camera")
        if camera not in self.camera_zones or obj.get("label") != "person":
            return False
        if obj.get("false_positive", True):
            return False
        score = obj.get("top_score") or obj.get("score") or 0.0
        if float(score) < self.min_score:
            return False
        return self.camera_zones[camera] in (obj.get("current_zones") or [])

    def handle_event(self, event: dict, source: str = "event") -> None:
        after = event.get("after") or {}
        camera = after.get("camera")
        if camera not in self.cameras or after.get("label") != "person":
            return
        obj_id = str(after.get("id", ""))
        if not obj_id:
            return
        kind = event.get("type")
        in_zone = kind != "end" and self._qualifies(after)
        now = self.clock()
        new_detection = False
        with self.lock:
            self.events_seen += 1
            cam = self.cameras[camera]
            before = cam.occupied()
            if source == "websocket":
                if in_zone:
                    cam.websocket_outside.pop(obj_id, None)
                else:
                    cam.websocket_outside[obj_id] = now
            if kind == "end":
                if obj_id in cam.active_ids:
                    cam.last_seen = now
                cam.active_ids.pop(obj_id, None)
                cam.stream_ids.discard(obj_id)
            elif in_zone:
                if obj_id not in cam.stream_ids:
                    cam.stream_ids.add(obj_id)
                    new_detection = True
                    frame_time = after.get("frame_time")
                    self._detections.append({
                        "camera": camera, "zone": self.camera_zones[camera], "source": source,
                        "received_at": now,
                        "frame_at": frame_time if isinstance(frame_time, (int, float)) else None,
                    })
                cam.active_ids[obj_id] = now
                cam.last_seen = now
            else:
                # Left the zone, or demoted to false positive: it no longer counts.
                if obj_id in cam.active_ids:
                    cam.last_seen = now
                cam.active_ids.pop(obj_id, None)
                cam.stream_ids.discard(obj_id)
            changed = cam.occupied() != before
        if changed or new_detection:
            self.wake.set()

    # ------------------------------------------------------------------ rest

    def _mqtt_ok_locked(self, now: float) -> bool:
        return (
            self.mqtt_connected
            and self.frigate_online is not False
            and (now - self.last_live_msg) <= MQTT_SILENCE_SECONDS
        )

    def mqtt_healthy(self) -> bool:
        now = self.clock()
        with self.lock:
            return self._mqtt_ok_locked(now)

    def poll_rest(self, fallback_interval: float = 2.0) -> None:
        """REST cross-check / fallback, called from the main loop every cycle.

        While MQTT is healthy this only *reaps* objects whose "end" message was lost,
        every ``reconcile_seconds``. It never re-adds objects, because REST only knows
        the zones an object has *ever* entered, not where it is now. When MQTT is not
        healthy, the events list becomes the primary source and is polled every
        ``fallback_interval`` seconds. One request covers all cameras; only ``limit`` is
        used, because ``in_progress=1`` hangs on Frigate 0.18.
        """
        now = self.clock()
        if not self.frigate_url:
            return
        fallback = not self.mqtt_healthy()
        interval = fallback_interval if fallback else self.reconcile_seconds
        with self.lock:
            if now - self._last_reconcile < interval:
                return
            self._last_reconcile = now
        try:
            resp = self._session.get(
                f"{self.frigate_url}/api/events",
                params={"cameras": ",".join(self.camera_zones), "labels": "person",
                        "limit": REST_LIMIT},
                timeout=self.timeout,
            )
            events = resp.json() if resp.status_code == 200 else None
        except Exception:
            events = None
        if not isinstance(events, list):
            return                       # rest_ok_at goes stale => unknown if MQTT is also down
        observed_at = self.clock()
        changed = False
        for camera, zone in self.camera_zones.items():
            mine = [e for e in events if e.get("camera") == camera]
            changed |= self.apply_rest_events(camera, zone, mine, observed_at, add=fallback)
        with self.lock:
            self.rest_ok_at = observed_at
        if changed:
            self.wake.set()

    def _rest_qualifies(self, e: dict, zone: str) -> bool:
        if e.get("false_positive"):
            return False
        if zone not in (e.get("zones") or []):
            return False
        data = e.get("data") or {}
        score = data.get("top_score") or e.get("top_score") or data.get("score") or 0.0
        return float(score) >= self.min_score

    def apply_rest_events(self, camera: str, zone: str, events: list, now: float,
                          add: bool = True) -> bool:
        """Apply one REST events listing for a camera. Returns True if occupancy changed.

        ``add=False`` (MQTT healthy): only drop active objects Frigate no longer lists
        as open. ``add=True`` (fallback): open in-zone events count as present. This
        over-counts someone who entered the zone and is still tracked elsewhere, which
        errs towards light ON.
        """
        open_ids = {str(e.get("id")) for e in events if not e.get("end_time")}
        with self.lock:
            cam = self.cameras[camera]
            before = cam.occupied()
            cam.websocket_outside = {
                oid: updated for oid, updated in cam.websocket_outside.items()
                if oid in open_ids or now - updated <= 10
            }
            for obj_id in list(cam.active_ids):
                if obj_id not in open_ids and now - cam.active_ids[obj_id] > 10:
                    cam.active_ids.pop(obj_id, None)
                    cam.stream_ids.discard(obj_id)
                    cam.last_seen = max(cam.last_seen, now)
            if add:
                cam.zone_count = 0        # MQTT counts are not trustworthy in fallback
                for e in events:
                    if not self._rest_qualifies(e, zone):
                        continue
                    obj_id = str(e.get("id"))
                    # REST lists zones visited at any point in the track. A live
                    # exit or end takes precedence over that historical membership.
                    if obj_id in cam.websocket_outside:
                        continue
                    if not e.get("end_time"):
                        if obj_id not in cam.active_ids:
                            self._detections.append({
                                "camera": camera, "zone": zone, "source": "REST",
                                "received_at": now, "frame_at": None,
                            })
                        cam.active_ids[obj_id] = now
                        cam.last_seen = now
                    else:
                        cam.last_seen = max(cam.last_seen, min(float(e["end_time"]), now))
            return cam.occupied() != before

    # ----------------------------------------------------------------- query

    def snapshot(self, *, consume_detections: bool = False) -> PresenceSnapshot:
        now = self.clock()
        with self.lock:
            for cam in self.cameras.values():
                cam.websocket_outside = {
                    oid: updated for oid, updated in cam.websocket_outside.items()
                    if now - updated <= STALE_OBJECT_SECONDS
                }
                for obj_id, updated in list(cam.active_ids.items()):
                    if now - updated > STALE_OBJECT_SECONDS:
                        cam.active_ids.pop(obj_id, None)
                        cam.stream_ids.discard(obj_id)
                if cam.zone_count and now - cam.zone_count_at > STALE_OBJECT_SECONDS:
                    cam.zone_count = 0
            now_cams = [c for c, cam in self.cameras.items() if cam.occupied()]
            last = max((cam.last_seen for cam in self.cameras.values()), default=0.0)
            if now_cams:
                since = 0.0
            elif last > 0:
                since = max(0.0, now - last)
            else:
                since = NEVER
            mqtt_ok = self._mqtt_ok_locked(now)
            rest_ok = (now - self.rest_ok_at) <= REST_FRESH_SECONDS
            if mqtt_ok:
                known, reason = True, "mqtt"
            elif rest_ok:
                known = True
                reason = "frigate-websocket + REST" if self.websocket_connected else "rest-fallback"
            else:
                known, reason = False, "detector unreachable (MQTT and REST)"
            detections = list(self._detections) if consume_detections else []
            if consume_detections:
                self._detections.clear()
            return PresenceSnapshot(
                known=known,
                occupied_now=bool(now_cams),
                seconds_since_last=since,
                cameras_now=now_cams,
                reason=reason,
                detections=detections,
            )
