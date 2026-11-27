"""Camera frame reader using Frigate snapshot API with ROI extraction and gamma linearization."""

import io
import time
import requests
import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any


@dataclass
class ROIStats:
    mean_luma: float
    p10: float
    p90: float
    contrast: float
    sky_luma: float
    timestamp: float
    frame_width: int
    frame_height: int


class CameraReader:
    def __init__(self, frigate_api_url: str, timeout: float = 3.0):
        self.api_url = frigate_api_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def fetch_snapshot(self, camera_id: str) -> Optional[np.ndarray]:
        url = f"{self.api_url}/api/{camera_id}/latest.jpg"
        try:
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 200 and resp.content:
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                return np.asarray(img, dtype=np.float32) / 255.0
        except Exception:
            return None
        return None

    def analyze_zone(
        self,
        camera_id: str,
        roi: Tuple[int, int, int, int],
        sky_roi: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[ROIStats]:
        frame = self.fetch_snapshot(camera_id)
        if frame is None:
            return None

        h, w, _ = frame.shape
        x, y, rw, rh = roi
        
        # Clamp to bounds
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        rw = max(1, min(rw, w - x))
        rh = max(1, min(rh, h - y))

        roi_patch = frame[y : y + rh, x : x + rw]

        # Standard sRGB to Rec.709 grayscale luma weights: Y = 0.2126 R + 0.7152 G + 0.0722 B
        raw_luma = (
            0.2126 * roi_patch[:, :, 0]
            + 0.7152 * roi_patch[:, :, 1]
            + 0.0722 * roi_patch[:, :, 2]
        )

        # Gamma linearization: luma^2.2 (so optical doubling matches value doubling)
        linear_luma = np.power(raw_luma, 2.2)

        mean_luma = float(np.mean(linear_luma))
        p10 = float(np.percentile(linear_luma, 10))
        p90 = float(np.percentile(linear_luma, 90))
        contrast = p90 - p10

        # Sky / reference ROI analysis for dual-ROI occlusion check
        sky_luma = 0.0
        if sky_roi:
            sx, sy, srw, srh = sky_roi
            sx = max(0, min(sx, w - 1))
            sy = max(0, min(sy, h - 1))
            srw = max(1, min(srw, w - sx))
            srh = max(1, min(srh, h - sy))
            sky_patch = frame[sy : sy + srh, sx : sx + srw]
            sky_raw = (
                0.2126 * sky_patch[:, :, 0]
                + 0.7152 * sky_patch[:, :, 1]
                + 0.0722 * sky_patch[:, :, 2]
            )
            sky_luma = float(np.mean(np.power(sky_raw, 2.2)))

        return ROIStats(
            mean_luma=round(mean_luma, 4),
            p10=round(p10, 4),
            p90=round(p90, 4),
            contrast=round(contrast, 4),
            sky_luma=round(sky_luma, 4),
            timestamp=time.time(),
            frame_width=w,
            frame_height=h,
        )

    def get_person_presence(self, camera_id: str, hold_seconds: float = 90.0) -> Tuple[bool, float]:
        """
        Check if Frigate detects an active person or recent person event on this camera.
        Returns:
            (is_present_or_held: bool, seconds_since_last_seen: float)
        """
        now = time.time()
        # 1. In-progress events specifically labeled 'person'
        try:
            resp = self.session.get(
                f"{self.api_url}/api/events?camera={camera_id}&label=person&in_progress=1",
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                in_prog = resp.json()
                if in_prog and isinstance(in_prog, list) and len(in_prog) > 0:
                    return True, 0.0
        except Exception:
            pass

        # 2. Recent completed person events
        try:
            resp = self.session.get(
                f"{self.api_url}/api/events?camera={camera_id}&label=person&limit=1",
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                events = resp.json()
                if events and isinstance(events, list) and len(events) > 0:
                    e = events[0]
                    end_time = e.get("end_time") or e.get("start_time") or 0.0
                    secs_ago = max(0.0, now - end_time)
                    if secs_ago <= hold_seconds:
                        return True, round(secs_ago, 1)
                    return False, round(secs_ago, 1)
        except Exception:
            pass

        return False, 9999.0

    def check_person_presence(self, camera_id: str, within_seconds: float = 60.0) -> bool:
        """Backwards compatible person presence check."""
        present, _ = self.get_person_presence(camera_id, within_seconds)
        return present
