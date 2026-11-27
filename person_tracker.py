"""Aggregate Frigate person detection across the staircase cameras.

A person on *any* staircase camera counts as presence for the whole staircase: the
lights are a single circuit, so partial occupancy is still occupancy. The hold timer
lives here (not in the policy module) so the safety envelope only sees one boolean.

If any camera cannot be queried, the surviving cameras are still used and the result
is marked ``stale=True`` with presence forced to True: losing part of the detector must
never be read as "the stairs are empty" and must not switch the lights off.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

NOBODY_SECONDS = 9999.0


@dataclass
class PersonState:
    is_present: bool = False
    cameras_with_person: List[str] = field(default_factory=list)
    seconds_since_last: float = NOBODY_SECONDS
    active_camera: str = ""
    healthy: bool = True
    stale: bool = False
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "is_present": self.is_present,
            "cameras_with_person": list(self.cameras_with_person),
            "seconds_since_last": round(self.seconds_since_last, 1),
            "active_camera": self.active_camera,
            "healthy": self.healthy,
            "stale": self.stale,
        }


class PersonTracker:
    def __init__(
        self,
        frigate_api_url: str,
        camera_ids: List[str],
        timeout: float = 1.5,
        cache_seconds: float = 0.75,
    ):
        self.api_url = frigate_api_url.rstrip("/")
        self.camera_ids = list(camera_ids)
        self.timeout = timeout
        self.cache_seconds = cache_seconds
        self.session = requests.Session()
        self._last: Optional[PersonState] = None
        self._last_at = 0.0

    def _get_events(self, camera_id: str, params: dict) -> Optional[list]:
        try:
            resp = self.session.get(
                f"{self.api_url}/api/events",
                params={"cameras": camera_id, "labels": "person", **params},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            return payload if isinstance(payload, list) else None
        except Exception:
            return None

    def camera_seconds_since_person(self, camera_id: str) -> Optional[float]:
        """Seconds since the last person on this camera; 0 if in progress, None on error."""
        in_progress = self._get_events(camera_id, {"in_progress": 1, "limit": 20})
        if in_progress is None:
            return None
        if in_progress:
            return 0.0

        recent = self._get_events(camera_id, {"limit": 1})
        if recent is None:
            return None
        if not recent:
            return NOBODY_SECONDS

        event = recent[0]
        last_seen = event.get("end_time") or event.get("start_time")
        if not last_seen:
            # A person is tracked but the event has no timestamp yet.
            return 0.0
        try:
            return max(0.0, time.time() - float(last_seen))
        except (TypeError, ValueError):
            return None

    def check_any_camera(self, hold_seconds: float = 120.0) -> PersonState:
        now = time.time()
        if self._last is not None and (now - self._last_at) <= self.cache_seconds:
            return self._last

        per_camera: Dict[str, Optional[float]] = {
            cam: self.camera_seconds_since_person(cam) for cam in self.camera_ids
        }
        measured = {cam: secs for cam, secs in per_camera.items() if secs is not None}
        healthy = len(measured) == len(self.camera_ids)

        if not measured:
            # Completely blind: fail safe by assuming the stairs are occupied.
            state = PersonState(
                is_present=True,
                seconds_since_last=0.0,
                healthy=False,
                stale=True,
                timestamp=now,
            )
            self._last, self._last_at = state, now
            return state

        seconds_since_last = min(measured.values())
        active_camera = ""
        if seconds_since_last < NOBODY_SECONDS:
            active_camera = min(measured, key=lambda cam: measured[cam])

        state = PersonState(
            # A partially observed staircase cannot be declared empty.
            is_present=True if not healthy else seconds_since_last <= hold_seconds,
            cameras_with_person=[
                cam for cam, secs in measured.items() if secs <= hold_seconds
            ],
            seconds_since_last=seconds_since_last,
            active_camera=active_camera,
            healthy=healthy,
            stale=not healthy,
            timestamp=now,
        )
        self._last, self._last_at = state, now
        return state

    @property
    def last(self) -> Optional[PersonState]:
        return self._last
