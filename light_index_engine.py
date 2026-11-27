"""Per-camera adaptive luma engine.

Turns a raw ``CameraAnalysis`` into the quantities the policy and the ML model need:

- EMA-smoothed staircase luma (1 Hz measurements are noisy)
- ``ambient_luma``: measured luma with the artificial bulb contribution removed while
  the lights are ON ("Model D"), so the engine can see through its own lighting and the
  system cannot oscillate on/off
- ``light_index``: ambient relative to a slowly learned daylight baseline per camera
- ``is_dark`` / ``is_dim`` / ``is_occluded`` classifications and a coarse transition
  event label for telemetry

All state is per camera: three stairwells, three different occlusion patterns.
"""

import collections
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from camera_reader import CameraAnalysis
from outdoor_reference import OutdoorState
from solar_anchor import SolarAnchorState

DARK = "DARK"
DIM = "DIM"
BRIGHT = "BRIGHT"


@dataclass
class CameraAssessment:
    camera_id: str
    name: str
    mean_luma: float
    smoothed_luma: float
    window_luma: float
    ambient_luma: float
    light_index: float
    slope: float
    event: str
    is_dark: bool
    is_dim: bool
    is_occluded: bool
    baseline: float
    timestamp: float
    is_bright: bool = False

    def as_dict(self) -> dict:
        return {
            "luma": round(self.smoothed_luma, 4),
            "raw_luma": round(self.mean_luma, 4),
            "ambient_luma": round(self.ambient_luma, 4),
            "window_luma": round(self.window_luma, 4),
            "light_index": round(self.light_index, 4),
            "slope": round(self.slope, 5),
            "event": self.event,
            "is_dark": self.is_dark,
            "is_dim": self.is_dim,
            "is_bright": self.is_bright,
            "is_occluded": self.is_occluded,
        }


class LightIndexEngine:
    def __init__(
        self,
        cameras_config: Dict[str, dict],
        dark_threshold: float = 0.18,
        dim_threshold: float = 0.30,
        bright_threshold: float = 0.30,
        ema_alpha: float = 0.25,
        history_length: int = 30,
    ):
        self.cameras_config = cameras_config
        self.dark_threshold = float(dark_threshold)
        self.dim_threshold = float(dim_threshold)
        self.bright_threshold = float(bright_threshold)
        self.ema_alpha = float(ema_alpha)
        self.history_length = int(history_length)

        self._history: Dict[str, collections.deque] = {
            cam: collections.deque(maxlen=self.history_length) for cam in cameras_config
        }
        self._smoothed: Dict[str, float] = {}
        self._ambient_smoothed: Dict[str, float] = {}
        # Learned daytime reference luma per camera (0.65 is a neutral starting point).
        self._baselines: Dict[str, float] = {cam: 0.65 for cam in cameras_config}

    def update(
        self,
        camera_id: str,
        analysis: CameraAnalysis,
        solar: SolarAnchorState,
        outdoor: Optional[OutdoorState] = None,
        switch_on: bool = False,
    ) -> CameraAssessment:
        cfg = self.cameras_config.get(camera_id, {})
        history = self._history.setdefault(camera_id, collections.deque(maxlen=self.history_length))
        baseline = self._baselines.setdefault(camera_id, 0.65)

        now = analysis.timestamp or time.time()
        current_luma = analysis.mean_luma
        history.append((now, current_luma))

        previous = self._smoothed.get(camera_id)
        smoothed = current_luma if previous is None else (
            self.ema_alpha * current_luma + (1.0 - self.ema_alpha) * previous
        )
        self._smoothed[camera_id] = smoothed

        # Model D: subtract the known artificial-light contribution from the *raw*
        # frame before smoothing. Subtracting from the EMA would leave the ambient
        # reading depressed for ~10 s after the relay turns on (and elevated after it
        # turns off), producing false darkness and false daylight.
        bulb_boost = float(cfg.get("bulb_luma_boost", 0.14))
        raw_ambient = max(0.0, current_luma - bulb_boost) if switch_on else current_luma
        previous_ambient = self._ambient_smoothed.get(camera_id)
        ambient_luma = raw_ambient if previous_ambient is None else (
            self.ema_alpha * raw_ambient + (1.0 - self.ema_alpha) * previous_ambient
        )
        self._ambient_smoothed[camera_id] = ambient_luma

        slope = 0.0
        if len(history) >= 2:
            t0, l0 = history[0]
            dt = now - t0
            if dt > 1.0:
                slope = (smoothed - l0) / dt

        # Learn the daylight baseline only from genuinely lit, unlit periods.
        if (
            not solar.is_night
            and solar.pv_watts > 200
            and solar.sun_elevation > 15
            and not switch_on
            and ambient_luma >= self.dim_threshold
        ):
            baseline = 0.005 * ambient_luma + 0.995 * baseline
            self._baselines[camera_id] = baseline

        is_dark = ambient_luma < self.dark_threshold
        is_dim = (not is_dark) and ambient_luma < self.dim_threshold
        is_bright = ambient_luma >= self.bright_threshold

        # Bright outside but dark on the stairs == daylight is being occluded.
        outdoor_bright = outdoor is not None and not outdoor.stale and (
            outdoor.brightness_index > 0.35
        )
        is_occluded = bool(
            is_dark
            and (
                outdoor_bright
                or analysis.window_luma > 0.30
                or solar.pv_watts > 100
            )
        )

        event = "STABLE"
        delta = current_luma - history[0][1] if len(history) > 1 else 0.0
        if delta > 0.10 and slope > 0.02:
            event = "LIGHTS_ON_STEP"
        elif delta < -0.10 and slope < -0.02:
            event = "LIGHTS_OFF_STEP"
        elif is_occluded:
            event = "OVERHEAD_OCCLUSION"
        elif slope > 0.005 and not solar.is_night:
            event = "DAWN_RAMP"
        elif slope < -0.005:
            event = "DUSK_RAMP"

        return CameraAssessment(
            camera_id=camera_id,
            name=cfg.get("name", camera_id),
            mean_luma=current_luma,
            smoothed_luma=round(smoothed, 5),
            window_luma=analysis.window_luma,
            ambient_luma=round(ambient_luma, 5),
            light_index=round(ambient_luma / max(0.05, baseline), 4),
            slope=round(slope, 5),
            event=event,
            is_dark=is_dark,
            is_dim=is_dim,
            is_occluded=is_occluded,
            baseline=round(baseline, 4),
            timestamp=now,
            is_bright=is_bright,
        )

    @staticmethod
    def consensus_dark(assessments: Sequence[CameraAssessment], min_votes: int = 2) -> bool:
        """2-of-N camera agreement so one dirty lens cannot switch the whole staircase."""
        votes = sum(1 for a in assessments if a.is_dark)
        return votes >= min_votes

    @staticmethod
    def consensus_label(labels: Sequence[str]) -> str:
        """Dominant darkness label across cameras; DARK wins ties for safety."""
        if not labels:
            return BRIGHT
        dark = sum(1 for label in labels if label == DARK)
        if dark >= 2 or (len(labels) == 1 and dark == 1):
            return DARK
        if any(label in (DARK, DIM) for label in labels):
            return DIM
        return BRIGHT
