"""Per-circuit decisions. Night overrides the daytime brightness and person policy.

The older hold-based policies are available only with event_policy=False.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

ON, OFF = "on", "off"
KEEP = "keep"          # desired state meaning: do not command, leave the relay as it is
MISSING_GRACE = 60.0   # seconds a camera may drop out before its DARK latch is released


@dataclass
class CameraLevel:
    ambient: Optional[float]           # None => no valid reading this cycle
    dark_threshold: float
    bright_threshold: float

    very_dark_threshold: Optional[float] = None
    very_bright_threshold: Optional[float] = None

    @classmethod
    def from_config(cls, ambient, cfg):
        return cls(ambient, cfg.dark_threshold, cfg.bright_threshold,
                   cfg.very_dark_threshold, cfg.very_bright_threshold)

    @property
    def level(self) -> str:
        if self.ambient is None or not 0 <= self.ambient <= 1:
            return "NONE"
        if self.very_bright_threshold is not None and self.ambient >= self.very_bright_threshold:
            return "VERY_BRIGHT"
        if self.ambient >= self.bright_threshold:
            return "BRIGHT"
        if self.ambient > self.dark_threshold:
            return "MID"
        very_dark = self.very_dark_threshold
        if very_dark is None:
            very_dark = self.dark_threshold / 2
        return "VERY_DARK" if self.ambient <= very_dark else "DARK"

    @property
    def eligible(self) -> bool:
        return self.level in ("VERY_DARK", "DARK", "MID")

    @property
    def bright_exit(self) -> float:
        """Hysteresis: once counting as bright, stay bright down to this level."""
        return self.bright_threshold - 0.10 * (self.bright_threshold - self.dark_threshold)

    @property
    def dark_reset(self) -> float:
        """Noise margin: a reading must rise above this to restart the DARK entry dwell."""
        return self.dark_threshold + 0.10 * (self.bright_threshold - self.dark_threshold)

    @property
    def dark_exit(self) -> float:
        return self.dark_threshold + 0.25 * (self.bright_threshold - self.dark_threshold)


@dataclass
class Inputs:
    now: float
    cameras: Dict[str, CameraLevel]
    presence_known: bool
    occupied_now: bool
    seconds_since_person: float        # inf if never seen
    relay_state: str                   # on | off | unknown
    sun_elevation: Optional[float] = None   # None => HA sun data unavailable
    manual_change_at: Optional[float] = None  # when a manual relay change was detected

    prediction: Optional[dict] = None
    accepted_view: Optional[str] = None
    restart_after: float = 0.0
    detection_live: bool = False
    sky_luma: Optional[float] = None
    ground_luma: Optional[float] = None


@dataclass
class Decision:
    desired: str
    mode: str
    reason: str
    entrance_desired: str
    is_night: bool
    levels: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "desired": self.desired,
            "mode": self.mode,
            "reason": self.reason,
            "entrance_desired": self.entrance_desired,
            "is_night": self.is_night,
            "levels": dict(self.levels),
        }


class Controller:
    def __init__(
        self,
        evening_on_min: int = 18 * 60,
        morning_off_min: int = 6 * 60,
        occupancy_hold: float = 0.0,
        dark_dwell: float = 20.0,
        bright_dwell: float = 180.0,
        min_on: float = 60.0,
        manual_override: float = 600.0,
        entrance_rule: str = "night_only",
        localtime=time.localtime,
        daytime_dark_occupancy: bool = False,
        darkness_or_person_only: bool = False,
        absolute_dark_sun_elevation: float = -6.0,
        absolute_dark_sky_luma: float = 0.03,
        absolute_dark_ground_luma: float = 0.02,
        event_policy: bool = True,
    ):
        self.evening_on_min = evening_on_min
        self.morning_off_min = morning_off_min
        self.occupancy_hold = occupancy_hold
        self.event_policy = event_policy
        self.dark_dwell = dark_dwell
        self.bright_dwell = bright_dwell
        self.min_on = min_on
        self.manual_override = manual_override
        self.entrance_rule = entrance_rule
        self.localtime = localtime
        self.daytime_dark_occupancy = daytime_dark_occupancy
        self.darkness_or_person_only = darkness_or_person_only
        self.absolute_dark_sun_elevation = absolute_dark_sun_elevation
        self.absolute_dark_sky_luma = absolute_dark_sky_luma
        self.absolute_dark_ground_luma = absolute_dark_ground_luma
        self._daylight_since = None
        self._last_check = None

        self._below_dark_since: Dict[str, Optional[float]] = {}
        self._above_exit_since: Dict[str, Optional[float]] = {}
        self._dark_latched: Dict[str, bool] = {}
        self._missing_since: Dict[str, float] = {}
        self._all_bright_since: Optional[float] = None
        self._not_dark_since: Optional[float] = None
        self._on_since: Optional[float] = None

    # ---------------------------------------------------------------- helpers

    def is_night(self, now: float, sun_elevation: Optional[float]) -> bool:
        lt = self.localtime(now)
        minute = lt.tm_hour * 60 + lt.tm_min
        if self.evening_on_min > self.morning_off_min:
            by_clock = minute >= self.evening_on_min or minute < self.morning_off_min
        else:
            by_clock = self.morning_off_min > minute >= self.evening_on_min
        return by_clock

    def _update_dark_latch(self, cam: str, level: CameraLevel, now: float) -> bool:
        amb = level.ambient
        if amb is None:
            # Short gaps keep the last verdict; a camera gone for longer than
            # MISSING_GRACE no longer holds the DARK latch (the others decide).
            missing = self._missing_since.setdefault(cam, now)
            if now - missing > MISSING_GRACE:
                self._dark_latched[cam] = False
                self._below_dark_since[cam] = None
                self._above_exit_since[cam] = None
            return self._dark_latched.get(cam, False)
        self._missing_since.pop(cam, None)
        if amb <= level.dark_threshold:
            if self._below_dark_since.get(cam) is None:
                self._below_dark_since[cam] = now
        elif amb > level.dark_reset:
            self._below_dark_since[cam] = None
        # Between dark_threshold and dark_reset: sensor noise, the entry dwell keeps running.
        recovered = amb > level.dark_exit
        if recovered:
            if self._above_exit_since.get(cam) is None:
                self._above_exit_since[cam] = now
        else:
            self._above_exit_since[cam] = None

        latched = self._dark_latched.get(cam, False)
        below = self._below_dark_since.get(cam)
        above = self._above_exit_since.get(cam)
        if not latched and below is not None and now - below >= self.dark_dwell:
            latched = True
        elif latched and above is not None and now - above >= self.dark_dwell:
            latched = False
        self._dark_latched[cam] = latched
        return latched

    @staticmethod
    def _level(level: CameraLevel) -> str:
        if level.ambient is None:
            return "NONE"
        if level.ambient <= level.dark_threshold:
            return "DARK"
        if level.ambient >= level.bright_threshold:
            return "BRIGHT"
        return "DIM"

    # ---------------------------------------------------------------- decide

    def decide(self, inp: Inputs) -> Decision:
        now = inp.now
        night = self.is_night(now, inp.sun_elevation)
        if self.event_policy:
            return self._event(inp, night)
        levels = {cam: self._level(lv) for cam, lv in inp.cameras.items()}
        dark_cams = [cam for cam, lv in inp.cameras.items() if self._update_dark_latch(cam, lv, now)]
        valid = [cam for cam, name in levels.items() if name != "NONE"]

        if night:
            return Decision(ON, "NIGHT", "Mandatory overnight lighting", ON, True, levels)

        # BRIGHT needs every configured camera: an offline camera is never "bright".
        # Once the all-bright dwell is running, bright_exit gives hysteresis.
        counting = self._all_bright_since is not None
        def is_bright(lv: CameraLevel) -> bool:
            if lv.ambient is None:
                return False
            return lv.ambient >= (lv.bright_exit if counting else lv.bright_threshold)
        all_bright = bool(inp.cameras) and all(is_bright(lv) for lv in inp.cameras.values())
        if all_bright:
            if self._all_bright_since is None:
                self._all_bright_since = now
        else:
            self._all_bright_since = None
        if dark_cams:
            self._not_dark_since = None
        elif self._not_dark_since is None:
            self._not_dark_since = now

        relay_on = inp.relay_state == ON
        if relay_on:
            if self._on_since is None:
                self._on_since = now
        else:
            self._on_since = None

        person_hold = inp.occupied_now or inp.seconds_since_person <= self.occupancy_hold

        def is_absolute_dark() -> bool:
            outdoor_ok = inp.sky_luma is not None and inp.ground_luma is not None
            if outdoor_ok:
                return (inp.sky_luma <= self.absolute_dark_sky_luma
                        and inp.ground_luma <= self.absolute_dark_ground_luma)
            if inp.sun_elevation is not None:
                return inp.sun_elevation <= self.absolute_dark_sun_elevation
            return False

        abs_dark = is_absolute_dark()

        def result(desired: str, mode: str, reason: str) -> Decision:
            if self.entrance_rule == "follow_staircase":
                entrance = desired if desired in (ON, OFF) else KEEP
            elif self.entrance_rule == "dark_or_person":
                entrance = ON if (abs_dark or person_hold) else OFF
            else:
                entrance = ON if night else OFF
            return Decision(desired, mode, reason, entrance, night, levels)

        healthy = bool(valid) and len(valid) == len(levels) and inp.presence_known and inp.detection_live
        daylight = (healthy and not night and (inp.sun_elevation or 0) >= 15
                    and (inp.sky_luma or 0) >= 0.15 and (inp.ground_luma or 0) >= 0.10)
        if not daylight:
            self._daylight_since = None
        elif (self._daylight_since is None or self._last_check is None
              or not 0 <= now - self._last_check <= 15):
            self._daylight_since = now
        self._last_check = now

        if self.darkness_or_person_only:
            if inp.manual_change_at is not None and now - inp.manual_change_at < self.manual_override:
                left = self.manual_override - (now - inp.manual_change_at)
                return result(KEEP, "MANUAL", f"Manual switch respected for another {left:.0f}s")
            if abs_dark:
                return result(ON, "DARK", "Absolute darkness detected")
            if person_hold:
                who = "on the stairs now" if inp.occupied_now else (
                    f"seen {inp.seconds_since_person:.0f}s ago")
                return result(ON, "OCCUPANCY", f"Person detected ({who})")
            if relay_on:
                on_for = now - (self._on_since if self._on_since is not None else now)
                if on_for < self.min_on:
                    return result(ON, "HOLD_ON", f"Minimum on-time ({on_for:.0f}/{self.min_on:.0f}s)")
            return result(OFF, "VACANT", "Not in absolute darkness and no person detected")

        if inp.manual_change_at is not None and now - inp.manual_change_at < self.manual_override:
            left = self.manual_override - (now - inp.manual_change_at)
            return result(KEEP, "MANUAL", f"Manual switch respected for another {left:.0f}s")

        if self.daytime_dark_occupancy:
            if not healthy:
                return result(ON, "DETECTOR_BLIND", "Incomplete camera or live detection coverage")
            if not daylight:
                return result(ON, "DARK", "Outdoor daylight insufficient or unavailable")
            if person_hold and (relay_on or not all_bright):
                return result(ON, "OCCUPANCY", "Person on stairs or within occupancy hold")
            if relay_on and (now - self._daylight_since < self.bright_dwell
                             or now - self._on_since < self.min_on):
                return result(ON, "HOLD_ON", "Confirming outdoor daylight and camera coverage")
            if not all_bright:
                return result(OFF, "VACANT", "Daylight confirmed and no recent person")

        if dark_cams:
            return result(ON, "DARK", f"Dark on {', '.join(dark_cams)}: lights on regardless of people")

        if not all_bright:
            dim = [c for c in inp.cameras if levels[c] != "BRIGHT"]
            if not inp.presence_known:
                return result(ON, "DETECTOR_BLIND",
                              f"Person detector unreachable, not bright on {', '.join(dim)}: fail-safe on")
            if person_hold:
                who = "on the stairs now" if inp.occupied_now else (
                    f"seen {inp.seconds_since_person:.0f}s ago")
                return result(ON, "OCCUPANCY", f"Not bright on {', '.join(dim)} and person {who}")

        if not valid:
            return result(KEEP, "NO_CAMERA", "No valid camera reading: holding current state")

        # Nothing requires light. Switch off only after the dwell and min-on guards.
        if relay_on:
            on_for = now - (self._on_since if self._on_since is not None else now)
            if on_for < self.min_on:
                return result(ON, "HOLD_ON", f"Minimum on-time ({on_for:.0f}/{self.min_on:.0f}s)")
            if all_bright:
                bright_for = now - self._all_bright_since
                if bright_for < self.bright_dwell:
                    return result(ON, "HOLD_ON",
                                  f"Daylight back, confirming ({bright_for:.0f}/{self.bright_dwell:.0f}s)")
                return result(OFF, "DAYLIGHT", "Daylight confirmed on all cameras")
            # Dim and nobody: only after the stairs have been out of DARK for the same
            # dwell, so a DARK<->DIM boundary (or a gain error) cannot cause hunting.
            clear_for = now - (self._not_dark_since if self._not_dark_since is not None else now)
            if clear_for < self.bright_dwell:
                return result(ON, "HOLD_ON",
                              f"Out of dark, confirming before off ({clear_for:.0f}/{self.bright_dwell:.0f}s)")
            return result(OFF, "VACANT", "Dim but nobody on the stairs")

        if all_bright:
            return result(OFF, "DAYLIGHT", "Daylight adequate on all cameras")
        return result(OFF, "VACANT", "Dim but nobody on the stairs")

    def _event(self, inp: Inputs, night: bool) -> Decision:
        # Service matches each event to its own view before aggregating a circuit.
        levels = {cam: lv.level for cam, lv in inp.cameras.items()}

        if night:
            return Decision(ON, "NIGHT", "Scheduled overnight lighting", ON, True, levels)

        def result(desired, mode, reason):
            return Decision(desired, mode, reason, OFF, False, levels)

        if inp.relay_state not in (ON, OFF):
            return result(KEEP, "RELAY_UNKNOWN", "Waiting for Home Assistant relay state")
        if (inp.relay_state == OFF and inp.accepted_view and inp.now < inp.restart_after):
            left = inp.restart_after - inp.now
            return result(KEEP, "COOLDOWN", f"Recently switched off, checking again in {left:.1f}s")

        # A lamp can make its own meter read bright. Only a previously
        # admitted request on an already-lit circuit may bypass the gate.
        continuing = inp.relay_state == ON and inp.accepted_view in inp.cameras
        if not continuing and not any(lv.eligible for lv in inp.cameras.values()):
            if not levels or "NONE" in levels.values():
                return result(OFF, "NO_CAMERA", "No confirmed low-light view")
            return result(OFF, "DAYLIGHT", "All views Bright or Very bright")
        if inp.occupied_now:
            return result(ON, "OCCUPANCY", f"Person request for {inp.accepted_view or 'low-light area'}")
        if inp.prediction:
            event = inp.prediction
            age = inp.now - event["at"]
            if 0 <= age < self.occupancy_hold and age < inp.seconds_since_person:
                return result(ON, "PREDICTED", f"Moving {event['direction']} from {event['camera']}, "
                              f"{self.occupancy_hold - age:.0f}s left")
        if 0 <= inp.seconds_since_person < self.occupancy_hold:
            return result(ON, "BUFFER",
                          f"Person buffer, {self.occupancy_hold - inp.seconds_since_person:.0f}s left")
        if inp.relay_state == ON:
            return result(OFF, "VACANT", "No active request or remaining hold")
        return result(OFF, "VACANT", "No person or route to a view below Bright")
