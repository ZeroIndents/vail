"""Light Index & Event Classifier Engine implementing PLAN.md ML-centred architecture."""

import time
import collections
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from camera_reader import ROIStats
from solar_anchor import SolarAnchorState


@dataclass
class ZoneAssessment:
    zone_id: str
    name: str
    mean_luma: float
    smoothed_luma: float
    ambient_luma: float
    light_index: float
    slope: float
    event: str
    is_dark: bool
    is_occluded: bool
    timestamp: float


class LightIndexEngine:
    def __init__(self, zones_config: Dict[str, dict]):
        self.zones_config = zones_config
        self.zone_histories = {}
        self.natural_baselines = {}  # Learned daylight reference per zone

        for zid in zones_config:
            self.zone_histories[zid] = collections.deque(maxlen=30)
            self.natural_baselines[zid] = 0.65  # Default daytime expected luma

    def update_zone(
        self,
        zone_id: str,
        stats: ROIStats,
        solar: SolarAnchorState,
        switch_state: str = "off",
    ) -> ZoneAssessment:
        cfg = self.zones_config.get(zone_id, {})
        history = self.zone_histories[zone_id]
        
        now = stats.timestamp
        current_luma = stats.mean_luma
        history.append((now, current_luma))

        # Compute Exponential Moving Average (EMA) smoothing (alpha = 0.25)
        if len(history) == 1:
            smoothed = current_luma
        else:
            prev_smoothed = history[-2][1]
            smoothed = 0.25 * current_luma + 0.75 * prev_smoothed

        # Ambient natural luma estimation:
        # If the artificial light is currently ON, subtract the known bulb boost (default ~0.14)
        # to accurately determine what the natural illumination level on the stairs is.
        bulb_boost = cfg.get("bulb_luma_boost", 0.14)
        if switch_state.lower() == "on":
            ambient_luma = max(0.0, smoothed - bulb_boost)
        else:
            ambient_luma = smoothed

        # Compute slope over the last 10 seconds
        slope = 0.0
        if len(history) >= 5:
            t0, l0 = history[0]
            dt = now - t0
            if dt > 1.0:
                slope = (smoothed - l0) / dt

        # Update learned natural baseline during bright daylight
        if not solar.is_night and solar.pv_watts > 200 and solar.sun_elevation > 15:
            self.natural_baselines[zone_id] = (
                0.005 * ambient_luma + 0.995 * self.natural_baselines[zone_id]
            )

        baseline = max(0.05, self.natural_baselines[zone_id])
        light_index = round(ambient_luma / baseline, 4)

        # Overhead Sun / Window Occlusion Discriminator:
        # When outside is bright (PV > 100W or sky ROI > 0.35) but stairs ambient is dark (< 0.22)
        # this indicates direct overhead midday sun or sun angle occlusion.
        dark_thresh = cfg.get("stair_dark_threshold", cfg.get("night_luma_threshold", 0.22))
        is_dark = ambient_luma < dark_thresh

        is_occluded = False
        if is_dark and (stats.sky_luma > 0.35 or solar.pv_watts > 100 or solar.sun_elevation > 25):
            is_occluded = True

        # Step vs. Ramp Event Classification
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

        return ZoneAssessment(
            zone_id=zone_id,
            name=cfg.get("name", zone_id),
            mean_luma=current_luma,
            smoothed_luma=round(smoothed, 4),
            ambient_luma=round(ambient_luma, 4),
            light_index=light_index,
            slope=round(slope, 5),
            event=event,
            is_dark=is_dark,
            is_occluded=is_occluded,
            timestamp=now,
        )

    def consensus_building_dark(self, assessments: List[ZoneAssessment]) -> bool:
        """2-of-N voting across cameras to prevent single camera fault or dirty lens from swaying control."""
        if not assessments:
            return False
        dark_votes = sum(1 for a in assessments if a.is_dark)
        return dark_votes >= 2
