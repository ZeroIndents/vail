"""Multi-camera snapshot reader with ROI extraction and gamma-linearized luma.

Every camera in the system is read through this module so that luma numbers are
directly comparable: Rec.709 weights on the sRGB frame followed by a 2.2 gamma
de-quantization, i.e. a value of 0.04 is twice the optical light of 0.02.

Frames are cached for a short window (``cache_seconds``) because each poll cycle reads
the same snapshot from more than one place (outdoor reference, luma engine, optional
calibration dump).
"""

import io
import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

GAMMA = 2.2


@dataclass
class CameraAnalysis:
    camera_id: str
    mean_luma: float
    window_luma: float
    p10: float
    p90: float
    contrast: float
    timestamp: float
    frame_width: int
    frame_height: int

    def as_dict(self) -> dict:
        return {
            "luma": round(self.mean_luma, 4),
            "window_luma": round(self.window_luma, 4),
            "p10": round(self.p10, 4),
            "p90": round(self.p90, 4),
            "contrast": round(self.contrast, 4),
            "width": self.frame_width,
            "height": self.frame_height,
        }


class CameraReader:
    def __init__(self, frigate_api_url: str,         timeout: float = 1.5, cache_seconds: float = 0.75):
        self.api_url = frigate_api_url.rstrip("/")
        self.timeout = timeout
        self.cache_seconds = cache_seconds
        self.session = requests.Session()
        self._cache: Dict[str, Tuple[float, np.ndarray]] = {}

    # ----------------------------------------------------------------- snapshots

    def fetch_snapshot(self, camera_id: str) -> Optional[np.ndarray]:
        """Return the latest frame as float32 HxWx3 in 0..1, or None on failure."""
        now = time.time()
        cached = self._cache.get(camera_id)
        if cached is not None and (now - cached[0]) <= self.cache_seconds:
            return cached[1]

        url = f"{self.api_url}/api/{camera_id}/latest.jpg"
        try:
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code != 200 or not resp.content:
                return None
            image = Image.open(io.BytesIO(resp.content)).convert("RGB")
            frame = np.asarray(image, dtype=np.float32) / 255.0
        except Exception:
            return None

        self._cache[camera_id] = (now, frame)
        return frame

    def clear_cache(self) -> None:
        self._cache.clear()

    # ---------------------------------------------------------------------- luma

    @staticmethod
    def clamp_roi(roi: Sequence[int], width: int, height: int) -> Tuple[int, int, int, int]:
        x, y, rw, rh = (int(v) for v in roi)
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        rw = max(1, min(rw, width - x))
        rh = max(1, min(rh, height - y))
        return x, y, rw, rh

    @staticmethod
    def linear_luma(patch: np.ndarray) -> np.ndarray:
        """Rec.709 luma of an RGB patch, gamma-linearized for physical brightness."""
        raw = (
            0.2126 * patch[:, :, 0]
            + 0.7152 * patch[:, :, 1]
            + 0.0722 * patch[:, :, 2]
        )
        return np.power(raw, GAMMA)

    def roi_luma(self, frame: np.ndarray, roi: Sequence[int]) -> float:
        h, w, _ = frame.shape
        x, y, rw, rh = self.clamp_roi(roi, w, h)
        return float(np.mean(self.linear_luma(frame[y : y + rh, x : x + rw])))

    def analyze(
        self,
        camera_id: str,
        stair_roi: Sequence[int],
        window_roi: Optional[Sequence[int]] = None,
    ) -> Optional[CameraAnalysis]:
        """Measure the staircase ROI plus the optional window/aperture reference ROI."""
        frame = self.fetch_snapshot(camera_id)
        if frame is None:
            return None

        h, w, _ = frame.shape
        x, y, rw, rh = self.clamp_roi(stair_roi, w, h)
        patch = frame[y : y + rh, x : x + rw]
        linear = self.linear_luma(patch)

        mean_luma = float(np.mean(linear))
        p10 = float(np.percentile(linear, 10))
        p90 = float(np.percentile(linear, 90))

        window_luma = 0.0
        if window_roi:
            wx, wy, wrw, wrh = self.clamp_roi(window_roi, w, h)
            window_luma = float(
                np.mean(self.linear_luma(frame[wy : wy + wrh, wx : wx + wrw]))
            )

        return CameraAnalysis(
            camera_id=camera_id,
            mean_luma=round(mean_luma, 5),
            window_luma=round(window_luma, 5),
            p10=round(p10, 5),
            p90=round(p90, 5),
            contrast=round(p90 - p10, 5),
            timestamp=time.time(),
            frame_width=w,
            frame_height=h,
        )

    # ------------------------------------------------------------------ raw frame

    def frame_as_image(self, camera_id: str):
        """Latest frame as a PIL image (used by calibration mode)."""
        frame = self.fetch_snapshot(camera_id)
        if frame is None:
            return None
        return Image.fromarray((frame * 255.0).clip(0, 255).astype(np.uint8))
