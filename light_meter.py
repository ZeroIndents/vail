"""Light measurement from Frigate snapshots.

Each camera is read as a small downscaled JPEG (``latest.jpg?height=N``). The reading
is the **median** gamma-linear Rec.709 luma inside a polygon covering only the stair
treads and landing. The median is used so that a person walking through, or a bright
patch of sun on one step, cannot swing the value.

A frame is rejected (``None``) instead of producing a bogus reading when:

* the HTTP request fails or the JPEG is undecodable;
* its aspect ratio does not match the camera's configured detect resolution, which
  is what Frigate's "No frames have been received" placeholder (16:9) looks like;
* Frigate's stats report the camera is not delivering frames (camera_fps < 1), or
  the stats are missing or stale (fail closed);
* Frigate's config (expected aspect) has not been loaded yet (fail closed);
* the JPEG has been byte-identical for ``FROZEN_SECONDS`` (frozen stream);
* Frigate timed out recently: all requests are skipped for ``BACKOFF_SECONDS``, so a
  hung Frigate cannot stall the control loop request after request.
"""

import hashlib

import io
import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image, ImageDraw

GAMMA = 2.2
STATS_REFRESH_SECONDS = 10.0   # below the 20 s dark dwell
STATS_MAX_AGE = 30.0          # stats older than this => cameras treated as not live
CONFIG_RETRY_SECONDS = 30.0
FROZEN_SECONDS = 30.0         # byte-identical JPEG for this long => frozen stream
BACKOFF_SECONDS = 10.0        # after a timeout/connection error, skip Frigate this long
ASPECT_TOLERANCE = 0.08


@dataclass
class Reading:
    camera_id: str
    luma: float          # median linear luma inside the polygon
    mean: float
    p10: float
    p90: float
    timestamp: float

    def as_dict(self) -> dict:
        return {
            "luma": round(self.luma, 4),
            "mean": round(self.mean, 4),
            "p10": round(self.p10, 4),
            "p90": round(self.p90, 4),
        }


def linear_luma(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luma of an HxWx3 0..1 RGB array, gamma-linearised (2.2)."""
    raw = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.power(np.clip(raw, 0.0, 1.0), GAMMA)


def polygon_mask(polygon: Sequence[Tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Boolean HxW mask for a polygon given in normalised 0..1 coordinates."""
    image = Image.new("L", (width, height), 0)
    points = [(x * (width - 1), y * (height - 1)) for x, y in polygon]
    ImageDraw.Draw(image).polygon(points, outline=1, fill=1)
    return np.asarray(image, dtype=bool)


class LightMeter:
    def __init__(self, frigate_url: str, timeout: float = 2.0, snapshot_height: int = 160):
        self.url = frigate_url.rstrip("/")
        self.timeout = timeout
        self.snapshot_height = int(snapshot_height)
        self.session = requests.Session()
        self._masks: Dict[Tuple[str, int, int, int], np.ndarray] = {}
        self._expected_aspect: Dict[str, float] = {}
        self._detecting = set()
        self._camera_fps: Dict[str, float] = {}
        self._stats_at = 0.0
        self._stats_ok_at = 0.0
        self._config_loaded = False
        self._config_tried_at = 0.0
        self._backoff_until = 0.0
        self._frame_hash: Dict[str, Tuple[str, float]] = {}
        self.last_error: Dict[str, str] = {}

    # ----------------------------------------------------------- frigate meta

    def _network_error(self, now: float) -> None:
        self._backoff_until = now + BACKOFF_SECONDS

    def _load_config(self) -> None:
        now = time.time()
        if now - self._config_tried_at < CONFIG_RETRY_SECONDS:
            return
        self._config_tried_at = now
        try:
            resp = self.session.get(f"{self.url}/api/config", timeout=self.timeout * 3)
            if resp.status_code != 200:
                return
            for cam_id, cam in (resp.json().get("cameras") or {}).items():
                detect = cam.get("detect") or {}
                w, h = detect.get("width"), detect.get("height")
                if w and h:
                    self._expected_aspect[cam_id] = float(w) / float(h)
            self._config_loaded = bool(self._expected_aspect)
        except (requests.Timeout, requests.ConnectionError):
            self._network_error(now)
        except Exception:
            pass

    def _refresh_stats(self, now: float) -> None:
        if now - self._stats_at < STATS_REFRESH_SECONDS:
            return
        self._stats_at = now
        try:
            resp = self.session.get(f"{self.url}/api/stats", timeout=self.timeout)
            if resp.status_code != 200:
                return
            cams = resp.json().get("cameras") or {}
            self._camera_fps = {
                cam: float((info or {}).get("camera_fps") or 0.0) for cam, info in cams.items()
            }
            self._detecting = {
                cam for cam, info in cams.items() if info and info.get("detection_enabled") is True
                and float(info.get("process_fps") or 0) >= 1
            }
            self._stats_ok_at = now
        except (requests.Timeout, requests.ConnectionError):
            self._network_error(now)
        except Exception:
            pass

    def detection_live(self, camera_id: str, now: float) -> bool:
        return camera_id in self._detecting and self.camera_live(camera_id, now)

    def camera_live(self, camera_id: str, now: Optional[float] = None) -> bool:
        """Fail closed: unknown or stale stats mean "not live"."""
        now = time.time() if now is None else now
        if now - self._stats_ok_at > STATS_MAX_AGE:
            return False
        fps = self._camera_fps.get(camera_id)
        return fps is not None and fps >= 1.0

    # --------------------------------------------------------------- frames

    def fetch(self, camera_id: str) -> Optional[np.ndarray]:
        """Latest downscaled frame as float32 HxWx3 0..1, or None if not trustworthy."""
        now = time.time()
        if now < self._backoff_until:
            self.last_error[camera_id] = "Frigate backoff after a timeout"
            return None
        if not self._config_loaded:
            self._load_config()
            if not self._config_loaded:
                self.last_error[camera_id] = "Frigate config not loaded yet"
                return None
        self._refresh_stats(now)
        if not self.camera_live(camera_id, now):
            self.last_error[camera_id] = "camera not live (stats missing, stale or fps<1)"
            return None
        try:
            resp = self.session.get(
                f"{self.url}/api/{camera_id}/latest.jpg",
                params={"height": self.snapshot_height},
                timeout=self.timeout,
            )
            if resp.status_code != 200 or not resp.content:
                self.last_error[camera_id] = f"HTTP {resp.status_code}"
                return None
            content = resp.content
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except (requests.Timeout, requests.ConnectionError) as exc:
            self._network_error(now)
            self.last_error[camera_id] = f"fetch failed: {exc}"
            return None
        except Exception as exc:
            self.last_error[camera_id] = f"fetch failed: {exc}"
            return None

        width, height = image.size
        expected = self._expected_aspect.get(camera_id)
        if expected is None:
            self.last_error[camera_id] = "camera unknown to Frigate config"
            return None
        actual = width / float(height)
        if abs(actual - expected) / expected > ASPECT_TOLERANCE:
            self.last_error[camera_id] = (
                f"placeholder/odd frame {width}x{height} (expected aspect {expected:.2f})"
            )
            return None

        digest = hashlib.blake2b(content, digest_size=16).hexdigest()
        previous = self._frame_hash.get(camera_id)
        if previous is not None and previous[0] == digest:
            if now - previous[1] > FROZEN_SECONDS:
                self.last_error[camera_id] = f"frozen: identical frame for {now - previous[1]:.0f}s"
                return None
        else:
            self._frame_hash[camera_id] = (digest, now)
        self.last_error.pop(camera_id, None)
        return np.asarray(image, dtype=np.float32) / 255.0

    def _mask(self, key: str, polygon, width: int, height: int) -> np.ndarray:
        cache_key = (key, width, height, hash(tuple(polygon)))
        mask = self._masks.get(cache_key)
        if mask is None:
            mask = polygon_mask(polygon, width, height)
            self._masks[cache_key] = mask
        return mask

    def measure_frame(self, camera_id: str, frame: np.ndarray, polygon) -> Optional[Reading]:
        height, width, _ = frame.shape
        mask = self._mask(camera_id, tuple(map(tuple, polygon)), width, height)
        values = linear_luma(frame)[mask]
        if values.size < 20:
            return None
        p10, median, p90 = np.percentile(values, [10, 50, 90])
        return Reading(
            camera_id=camera_id,
            luma=float(median),
            mean=float(values.mean()),
            p10=float(p10),
            p90=float(p90),
            timestamp=time.time(),
        )

    def read(self, camera_id: str, polygon) -> Optional[Reading]:
        frame = self.fetch(camera_id)
        if frame is None:
            return None
        return self.measure_frame(camera_id, frame, polygon)
