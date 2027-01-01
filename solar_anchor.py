"""Solar anchor monitor - connects to Home Assistant to fetch astronomical and PV metrics."""

import time
import requests
from dataclasses import dataclass
from typing import Optional


@dataclass
class SolarAnchorState:
    sun_elevation: float
    is_sun_below_horizon: bool
    pv_watts: float
    is_night: bool
    timestamp: float
    sun_azimuth: float = 0.0
    data_available: bool = True


class SolarAnchor:
    def __init__(
        self,
        hass_url: str,
        hass_token: str,
        sun_entity: str = "sun.sun",
        solar_entity: str = "sensor.solar_power",
        night_solar_threshold: float = 20.0,
        night_sun_elevation_threshold: float = 0.0,
        timeout: float = 1.5,
    ):
        self.hass_url = hass_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {hass_token}",
            "Content-Type": "application/json",
        }
        self.sun_entity = sun_entity
        self.solar_entity = solar_entity
        self.night_solar_threshold = night_solar_threshold
        self.night_sun_elevation_threshold = night_sun_elevation_threshold
        self.timeout = timeout
        self.session = requests.Session()

    def get_state(self) -> SolarAnchorState:
        # Default fallback
        sun_elevation = -10.0
        sun_azimuth = 0.0
        is_sun_below = True
        pv_watts = 0.0
        sun_ok = False

        # Query sun entity
        try:
            resp = self.session.get(
                f"{self.hass_url}/api/states/{self.sun_entity}",
                headers=self.headers,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                attrs = data.get("attributes", {})
                # "unavailable"/"unknown" carry no attributes; treating that as
                # night would light the building in daylight during an HA reload.
                sun_ok = (
                    data.get("state") not in ("unavailable", "unknown", "")
                    and "elevation" in attrs
                )
                sun_elevation = float(attrs.get("elevation", -10.0))
                sun_azimuth = float(attrs.get("azimuth", 0.0))
                is_sun_below = data.get("state") == "below_horizon" or sun_elevation < 0.0
        except Exception:
            pass

        # Query solar power entity
        try:
            resp = self.session.get(
                f"{self.hass_url}/api/states/{self.solar_entity}",
                headers=self.headers,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                raw_state = data.get("state", "0")
                unit = data.get("attributes", {}).get("unit_of_measurement", "W")
                val = float(raw_state)
                if unit == "kW":
                    val *= 1000.0
                pv_watts = max(0.0, val)
        except Exception:
            pass

        # At night: both solar is zero/low AND sun is below horizon
        is_night = (pv_watts < self.night_solar_threshold) and (
            sun_elevation < self.night_sun_elevation_threshold or is_sun_below
        )

        return SolarAnchorState(
            sun_elevation=round(sun_elevation, 2),
            is_sun_below_horizon=is_sun_below,
            pv_watts=round(pv_watts, 2),
            is_night=is_night,
            timestamp=time.time(),
            sun_azimuth=round(sun_azimuth, 2),
            data_available=sun_ok,
        )
