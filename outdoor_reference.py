"""Outdoor brightness reference built on the DemoEntry camera.

The outdoor camera is the system's ground truth for "is the sun actually shining?".
The three staircase cameras only see the inside of the stairwell, so without this
reference a dark interior looks identical to night-time regardless of the weather.

Two ROIs are measured on the DemoEntry frame:
- ``sky_roi``    top band, mostly sky -> direct daylight
- ``ground_roi`` bottom band, structures/ground -> reflected ambient light

Luma is gamma-linearized (``luma ** 2.2``) exactly like ``camera_reader`` so values are
comparable across modules.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from camera_reader import CameraReader
from solar_anchor import SolarAnchorState


@dataclass
class OutdoorState:
    sky_luma: float = 0.0
    ground_luma: float = 0.0
    brightness_index: float = 0.0
    pv_watts: float = 0.0
    sun_elevation: float = 0.0
    is_overcast: bool = False
    stale: bool = True
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "sky_luma": round(self.sky_luma, 4),
            "ground_luma": round(self.ground_luma, 4),
            "brightness_index": round(self.brightness_index, 4),
            "pv_watts": round(self.pv_watts, 2),
            "sun_elevation": round(self.sun_elevation, 2),
            "is_overcast": self.is_overcast,
            "stale": self.stale,
        }


class OutdoorReference:
    def __init__(
        self,
        camera_reader: CameraReader,
        camera_id: str,
        sky_roi,
        ground_roi,
        overcast_sky_luma: float = 0.35,
        overcast_pv_watts: float = 150.0,
        overcast_min_elevation: float = 10.0,
    ):
        self.camera_reader = camera_reader
        self.camera_id = camera_id
        self.sky_roi = tuple(sky_roi)
        self.ground_roi = tuple(ground_roi)
        self.overcast_sky_luma = overcast_sky_luma
        self.overcast_pv_watts = overcast_pv_watts
        self.overcast_min_elevation = overcast_min_elevation
        self._last: Optional[OutdoorState] = None

    def analyze(self, solar: SolarAnchorState) -> OutdoorState:
        """Measure the outdoor camera and combine with PV production.

        On a camera failure the previous reading is returned with ``stale=True`` so a
        single dropped frame cannot make the staircase look darker than it is.
        """
        now = time.time()
        frame = self.camera_reader.fetch_snapshot(self.camera_id)
        if frame is None:
            if self._last is not None:
                self._last.pv_watts = solar.pv_watts
                self._last.sun_elevation = solar.sun_elevation
                self._last.timestamp = now
                self._last.stale = True
                return self._last
            return OutdoorState(
                pv_watts=solar.pv_watts,
                sun_elevation=solar.sun_elevation,
                stale=True,
                timestamp=now,
            )

        sky_luma = self.camera_reader.roi_luma(frame, self.sky_roi)
        ground_luma = self.camera_reader.roi_luma(frame, self.ground_roi)

        # Sky dominates the index; ground adds ambient/reflected light.
        brightness_index = 0.65 * sky_luma + 0.35 * ground_luma

        # Sky bright but the panels are producing little -> cloud cover, not dusk.
        is_overcast = (
            sky_luma >= self.overcast_sky_luma
            and solar.pv_watts < self.overcast_pv_watts
            and solar.sun_elevation >= self.overcast_min_elevation
        )

        state = OutdoorState(
            sky_luma=round(sky_luma, 5),
            ground_luma=round(ground_luma, 5),
            brightness_index=round(brightness_index, 5),
            pv_watts=solar.pv_watts,
            sun_elevation=solar.sun_elevation,
            is_overcast=is_overcast,
            stale=False,
            timestamp=now,
        )
        self._last = state
        return state

    @property
    def last(self) -> Optional[OutdoorState]:
        return self._last
