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
can distinguish a missing detector from an empty area.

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

from stair_path import MAX_APPROACH_AGE, Tracks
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
    views: Dict[str, str] = field(default_factory=dict)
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
    views_now: list[str] = field(default_factory=list)
    seconds_by_view: Dict[str, float] = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    tracks_by_view: dict = field(default_factory=dict)
    departures: tuple = ()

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
        entrance=None,
        views=None,
        routes=(),
    ):
        self.camera_zones = dict(camera_zones)          # camera -> zone name
        self.entrance = entrance
        sizes = {c.camera_id: c.detect_size for c in (views or {}).values() if c.detect_size}
        self.tracks = Tracks(routes, sizes)
        # Keep the short motion history through Bright/Mid changes. Only
        # target_windows permits an actual request to the controller.
        self.tracking_windows = {}
        self.pending_routes = {}
        self.target_windows = {}
        self.last_view = {}
        self._departures = deque(maxlen=256)
        self.predictions = {}
        self.default_view = {c.camera_id: name for name, c in (views or {}).items()
                             if c.person_box is None}
        self.regions = {name: c for name, c in (views or {}).items() if c.person_box}
        if entrance:
            self.camera_zones.setdefault(entrance.camera_id, "")
        self.zone_to_camera = {z: c for c, z in camera_zones.items() if z}
        self.min_score = float(min_score)
        self.prefix = topic_prefix.rstrip("/")
        self.frigate_url = frigate_url.rstrip("/")
        self.timeout = timeout
        self.reconcile_seconds = float(reconcile_seconds)
        self.clock = clock

        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.cameras: Dict[str, CameraPresence] = {c: CameraPresence() for c in self.camera_zones}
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
        for zone in self.zone_to_camera:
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
                    self.tracks.points.clear()
                    self.pending_routes.clear()
                    for cam in self.cameras.values():
                        cam.active_ids.clear()
                        cam.views.clear()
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
        if self.camera_zones[camera] and self.camera_zones[camera] in (obj.get("current_zones") or []):
            return True
        # Live Frigate boxes are absolute xyxy. Restrict early arrivals to
        # the doorway, so people elsewhere in the view do not turn lights on.
        box = obj.get("box")
        if not self.entrance or camera != self.entrance.camera_id or not box or len(box) != 4:
            return False
        width, height = self.entrance.detect_size
        return self._in_doorway((box[0] + box[2]) / (2 * width), box[3] / height)

    def _in_doorway(self, x, y):
        left, top, right, bottom = self.entrance.person_box
        return left <= x <= right and top <= y <= bottom

    def _view(self, camera, box=None, data=None):
        for name, region in self.regions.items():
            if region.camera_id != camera:
                continue
            if box and len(box) == 4:
                width, height = region.detect_size
                x, y = (box[0] + box[2]) / (2 * width), box[3] / height
            elif data and data.get("path_data"):
                x, y = data["path_data"][-1][0]
            elif data and data.get("box"):
                left, top, width, height = data["box"]
                x, y = left + width / 2, top + height
            else:
                continue
            left, top, right, bottom = region.person_box
            if left <= x <= right and top <= y <= bottom:
                return name
        return self.default_view.get(camera, camera)

    def set_tracking_targets(self, deadlines, eligible, now):
        """Keep movement through brightness changes, never through meter outages."""
        def windows(previous, targets):
            result = {}
            for target in targets:
                until = deadlines[target]
                if until >= now:
                    start, old_until = previous.get(target, (now, now))
                    result[target] = (start if old_until >= now else now, until)
            return result

        with self.lock:
            self.tracking_windows = windows(self.tracking_windows, deadlines)
            self.target_windows = windows(self.target_windows, eligible)
            for target in list(self.predictions):
                if (target not in self.target_windows
                        or self.predictions[target]["at"] < self.target_windows[target][0]):
                    del self.predictions[target]
            active = {r.camera for r in self.tracks.routes if r.target in self.tracking_windows}
            for key in list(self.tracks.points):
                if key[0] not in active:
                    del self.tracks.points[key]

            # A route crossing can land between light samples. Recheck it
            # once a low reading arrives, only while this same track is live.
            for target, event in list(self.pending_routes.items()):
                crossed = event["crossed_at"]
                cam = self.cameras[event["camera"]]
                if (target not in self.tracking_windows
                        or crossed < self.tracking_windows[target][0]
                        or now - crossed > MAX_APPROACH_AGE
                        or event["event_id"] not in cam.active_ids):
                    del self.pending_routes[target]
                elif target in self.target_windows:
                    self.predictions[target] = dict(event, at=now)
                    del self.pending_routes[target]

    def _predict(self, camera, oid, obj, now, *, rest=False):
        routes = [r for r in self.tracks.routes if r.camera == camera
                  and r.target in self.tracking_windows and now <= self.tracking_windows[r.target][1]]
        if not routes:
            return False
        match = self.tracks.observe(camera, oid, obj, now, routes=routes,
                                    windows=self.tracking_windows, rest=rest)
        if match is None:
            return False
        route, crossed = match
        event = dict(camera=camera, direction=route.direction, crossed_at=crossed, event_id=oid)
        window = self.target_windows.get(route.target)
        if not window:
            self.pending_routes[route.target] = event
            return False
        # REST may resend the complete path when a destination reopens.
        if rest and crossed < window[0]:
            return False
        self.pending_routes.pop(route.target, None)
        self.predictions[route.target] = dict(event, at=now)
        return True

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
            # A person may leave one circuit while the same camera still
            # sees somebody on the other. Wake on that view change too.
            departed = None
            if not in_zone:
                departed = cam.views.pop(obj_id, None)
                if obj_id in cam.active_ids:
                    cam.last_seen = now
                self.tracks.forget(camera, obj_id)
                cam.active_ids.pop(obj_id, None)
                cam.stream_ids.discard(obj_id)
            else:
                view = self._view(camera, box=after.get("box"))
                self.last_view[view] = now
                new_detection = self._predict(camera, obj_id, after, now)
                if obj_id not in cam.stream_ids or view != cam.views.get(obj_id):
                    departed = cam.views.get(obj_id)
                    cam.views[obj_id] = view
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
            if departed and departed != cam.views.get(obj_id):
                self._departures.append((departed, obj_id, now))
                self.last_view[departed] = now
            changed = cam.occupied() != before or (
                departed is not None and departed not in cam.views.values()
            )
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
        data = e.get("data") or {}
        if not zone or zone not in (e.get("zones") or []):
            # REST's best frame is normalised xywh, not a live position.
            # Use it only when there is no live stream to report the exit.
            if self.websocket_connected or not self.entrance or e.get("camera") != self.entrance.camera_id:
                return False
            path = data.get("path_data")
            box = data.get("box")
            if path:
                x, y = path[-1][0]
            elif box and len(box) == 4:
                x, y = box[0] + box[2] / 2, box[1] + box[3]
            else:
                return False
            if not self._in_doorway(x, y):
                return False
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
        ended_ids = {str(e.get("id")) for e in events if e.get("end_time")}
        open_ids = {str(e.get("id")) for e in events if not e.get("end_time")}
        with self.lock:
            cam = self.cameras[camera]
            before = cam.occupied()
            previous_tracks = dict(cam.views)
            previous_views = set(previous_tracks.values())
            predicted = False
            cam.websocket_outside = {
                oid: updated for oid, updated in cam.websocket_outside.items()
                if oid in open_ids or now - updated <= 10
            }
            for obj_id in list(cam.active_ids):
                if obj_id in ended_ids or (obj_id not in open_ids and now - cam.active_ids[obj_id] > 10):
                    cam.active_ids.pop(obj_id, None)
                    cam.stream_ids.discard(obj_id)
                    cam.last_seen = max(cam.last_seen, now)
            if add:
                cam.zone_count = 0        # MQTT counts are not trustworthy in fallback
                for e in events:
                    if not self._rest_qualifies(e, zone):
                        if not zone and not self.websocket_connected:
                            cam.active_ids.pop(str(e.get("id")), None)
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
                        if obj_id not in cam.stream_ids or not self.websocket_connected:
                            view = self._view(camera, data=e.get("data"))
                            cam.views[obj_id] = view
                        predicted |= self._predict(camera, obj_id, e.get("data") or {}, now, rest=True)
                        cam.active_ids[obj_id] = now
                        cam.last_seen = now
                    else:
                        cam.last_seen = max(cam.last_seen, min(float(e["end_time"]), now))
            for oid in cam.views.keys() - cam.active_ids.keys():
                self.tracks.forget(camera, oid)
                del cam.views[oid]
            for oid, view in previous_tracks.items():
                if cam.views.get(oid) != view:
                    self._departures.append((view, oid, now))
            current_views = set(cam.views.values())
            for view in previous_views | current_views:
                self.last_view[view] = now
            return predicted or cam.occupied() != before or current_views != previous_views

    # ----------------------------------------------------------------- query

    def snapshot(self, *, consume_detections: bool = False) -> PresenceSnapshot:
        now = self.clock()
        with self.lock:
            for camera, cam in self.cameras.items():
                cam.websocket_outside = {
                    oid: updated for oid, updated in cam.websocket_outside.items()
                    if now - updated <= STALE_OBJECT_SECONDS
                }
                for obj_id, updated in list(cam.active_ids.items()):
                    if now - updated > STALE_OBJECT_SECONDS:
                        self.tracks.forget(camera, obj_id)
                        cam.active_ids.pop(obj_id, None)
                        cam.stream_ids.discard(obj_id)
                if cam.zone_count and now - cam.zone_count_at > STALE_OBJECT_SECONDS:
                    cam.zone_count = 0
                cam.views = {k: v for k, v in cam.views.items() if k in cam.active_ids}
            now_cams = [c for c, cam in self.cameras.items() if cam.occupied()]
            tracks = {}
            for camera in now_cams:
                cam = self.cameras[camera]
                if cam.views:
                    for oid, view in cam.views.items():
                        tracks.setdefault(view, []).append(oid)
                else:
                    # A count-only MQTT report has no Frigate thumbnail.
                    tracks[self.default_view.get(camera, camera)] = [None]
            views = set(tracks)
            for view in views:
                self.last_view[view] = now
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
            departures = tuple(self._departures) if consume_detections else ()
            if consume_detections:
                self._detections.clear()
                self._departures.clear()
            return PresenceSnapshot(
                known=known,
                occupied_now=bool(now_cams),
                seconds_since_last=since,
                cameras_now=now_cams,
                views_now=sorted(views),
                reason=reason,
                detections=detections,
                seconds_by_view={view: max(0.0, now - ts) for view, ts in self.last_view.items()},
                predictions=dict(self.predictions),
                tracks_by_view=tracks, departures=departures,
            )
