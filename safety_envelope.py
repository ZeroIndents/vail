"""Deterministic safety envelope and Home Assistant actuator for Staircase Light Automation.

Core Operating Principles:
1. FULL-TIME NIGHT OPERATION:
   - Lights stay ON all night from evening sunset/dusk until morning sunrise/dawn (~06:15 AM).
   - ZERO video analysis, zero person gating, zero power-saving shutoffs, zero curfews.
   - Matches standard Home Assistant baseline behavior unconditionally.

2. DAYTIME ML OCCLUSION & PERSON-GATED OPERATION:
   - Midday overhead sun or sun angles occlude light through the window/grills,
     making the staircase interior pitch black.
   - Continuously analyze the video feed 24/7.
   - Turn ON: When the stairwell is DARK (overhead sun/storm) AND a person enters/uses the stairs.
   - Hold: Keep lights ON while person is present, plus an occupancy hold timer (default 90s).
   - Turn OFF: Turn OFF during daytime once the person departs (hold timer expires) or natural
     daylight adequately illuminates the stairs.
   - Model D verification: Verifies scene luma increases (+0.04) whenever turning ON.
"""

import time
import requests
from typing import List, Dict, Optional
from solar_anchor import SolarAnchorState
from light_index_engine import ZoneAssessment


class SafetyEnvelope:
    def __init__(
        self,
        hass_url: str,
        hass_token: str,
        switches: List[str],
        occupancy_hold_seconds: int = 90,
        dark_streak_seconds: int = 3,
        bright_streak_seconds: int = 30,
        cooldown_seconds: int = 5,
        post_verify_seconds: int = 15,
        morning_off_hour: int = 6,
        morning_off_minute: int = 15,
        evening_on_hour: int = 17,
        evening_on_minute: int = 30,
    ):
        self.hass_url = hass_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {hass_token}",
            "Content-Type": "application/json",
        }
        self.switches = switches
        self.occupancy_hold_seconds = occupancy_hold_seconds
        self.dark_streak_seconds = dark_streak_seconds
        self.bright_streak_seconds = bright_streak_seconds
        self.cooldown_seconds = cooldown_seconds
        self.post_verify_seconds = post_verify_seconds

        self.morning_off_min = morning_off_hour * 60 + morning_off_minute  # 06:15 AM
        self.evening_on_min = evening_on_hour * 60 + evening_on_minute    # 17:30 PM

        self.session = requests.Session()
        self.last_command_time = 0.0
        self.current_switch_state = "unknown"

        # Model D: Post-command verification state
        self.pending_verification = False
        self.verify_deadline = 0.0
        self.pre_command_luma = 0.0
        self.fault_detected = False
        self.fault_message = ""

        # Query initial switch state from Home Assistant
        init_states = self.get_switch_states()
        if self.switches and self.switches[0] in init_states:
            self.current_switch_state = init_states[self.switches[0]]
            print(f"Initial switch state from HA: {self.current_switch_state.upper()}")

    def get_switch_states(self) -> Dict[str, str]:
        results = {}
        for sw in self.switches:
            try:
                resp = self.session.get(
                    f"{self.hass_url}/api/states/{sw}",
                    headers=self.headers,
                    timeout=3.0,
                )
                if resp.status_code == 200:
                    results[sw] = resp.json().get("state", "unknown")
            except Exception:
                results[sw] = "error"
        return results

    def is_night_period(self, now: float, solar: SolarAnchorState) -> bool:
        """
        Determines if we are in the night period (from dusk/sunset until morning dawn/sunrise).
        Night is active if:
        - Clock is evening/night (>= 17:30) or before morning sunrise (< 06:15)
        - OR sun is astronomically below horizon (sun_elevation <= 0.0)
        """
        lt = time.localtime(now)
        cur_min = lt.tm_hour * 60 + lt.tm_min

        # Time schedule: evening (17:30) through midnight to morning (06:15)
        time_says_night = (cur_min >= self.evening_on_min) or (cur_min < self.morning_off_min)

        # Solar / astronomical sun state
        solar_says_night = solar.is_sun_below_horizon or (solar.sun_elevation <= 0.0) or solar.is_night

        return time_says_night or solar_says_night

    def set_switches(self, target_state: str, current_luma: float, reason: str = ""):
        service = "turn_on" if target_state == "on" else "turn_off"
        now = time.time()
        print(f"[{time.strftime('%X')}] [ACTUATOR] Switches -> {target_state.upper()} ({reason})")

        for sw in self.switches:
            try:
                self.session.post(
                    f"{self.hass_url}/api/services/switch/{service}",
                    headers=self.headers,
                    json={"entity_id": sw},
                    timeout=3.0,
                )
            except Exception as e:
                print(f"Error switching {sw}: {e}")

        self.current_switch_state = target_state
        self.last_command_time = now

        # Model D verification when turning on
        if target_state == "on":
            self.pending_verification = True
            self.verify_deadline = now + self.post_verify_seconds
            self.pre_command_luma = current_luma
            self.fault_detected = False
            self.fault_message = ""

    def evaluate_and_act(
        self,
        staircase_is_dark: bool,
        solar: SolarAnchorState,
        assessment: ZoneAssessment,
        person_present: bool = False,
        person_secs_ago: float = 9999.0,
    ) -> dict:
        now = time.time()
        current_luma = assessment.smoothed_luma
        ambient_luma = assessment.ambient_luma
        is_night = self.is_night_period(now, solar)

        # Model D post-command verification check
        if self.pending_verification and now >= self.verify_deadline:
            self.pending_verification = False
            luma_gain = current_luma - self.pre_command_luma
            if luma_gain < 0.03:
                self.fault_detected = True
                self.fault_message = f"Fault: Switched ON but scene luma failed to increase (gain={luma_gain:.3f})"
                print(f"[{time.strftime('%X')}] ⚠️ [MODEL D FAULT] {self.fault_message}")
            else:
                self.fault_detected = False
                print(f"[{time.strftime('%X')}] ✅ [MODEL D VERIFIED] Scene brightened by +{luma_gain:.3f}")

        in_cooldown = (now - self.last_command_time) < self.cooldown_seconds
        mode = "NIGHT_FULL_TIME" if is_night else "DAYTIME"
        desired_state = self.current_switch_state
        reason = ""

        # --- Policy Logic ---

        if is_night:
            # 1. FULL-TIME NIGHT OPERATION:
            # Unconditionally ON throughout the entire night until morning sunrise.
            # ZERO camera analysis, zero person gating, zero power-saving shutoffs, zero curfews.
            desired_state = "on"
            reason = "Night full-time: continuous lighting until morning sunrise (no analysis)"

        else:
            # 2. DAYTIME CAMERA-FIRST & PERSON-GATED OPERATION:
            # Problem: Midday overhead sun or sun angles occlude window light, making stairwell very dark.
            # Requirement: When stairwell is dark AND a person comes during the day -> turn ON appropriately.
            # When stairwell is bright -> keep OFF (daylight suffices).
            # When person leaves -> turn OFF after occupancy hold timeout.

            if self.current_switch_state == "on":
                # Currently ON during daytime:
                # Keep ON if person was seen within occupancy hold seconds
                if person_present or (person_secs_ago <= self.occupancy_hold_seconds):
                    desired_state = "on"
                    reason = f"Daytime occupancy hold: person active (last seen {person_secs_ago:.0f}s ago)"
                elif ambient_luma >= 0.30:
                    # Natural ambient daylight returned and is sufficient
                    desired_state = "off"
                    reason = f"Daytime: natural daylight illuminates stairwell (ambient={ambient_luma:.3f})"
                else:
                    # Person left and hold timer expired
                    desired_state = "off"
                    reason = f"Daytime: person departed > {self.occupancy_hold_seconds}s ago, returning to idle"

            else:
                # Currently OFF during daytime:
                # Turn ON if stairwell is dark AND a person comes/is present
                if staircase_is_dark and (person_present or person_secs_ago <= 15.0):
                    desired_state = "on"
                    reason = f"Daytime adaptive: stairwell dark (overhead sun/occlusion) & person detected (seen {person_secs_ago:.0f}s ago)"
                elif staircase_is_dark:
                    desired_state = "off"
                    reason = "Daytime: stairwell is dark (overhead sun/occlusion), idle awaiting person arrival"
                else:
                    desired_state = "off"
                    reason = "Daytime: natural daylight illuminates stairwell"

        # Apply state transition
        if desired_state != self.current_switch_state and desired_state in ["on", "off"]:
            if not in_cooldown or (desired_state == "on" and is_night):
                self.set_switches(desired_state, current_luma, reason)

        return {
            "mode": mode,
            "desired_state": desired_state,
            "switch_state": self.current_switch_state,
            "reason": reason,
            "ambient_luma": round(ambient_luma, 4),
            "is_night": is_night,
            "person_present": person_present,
            "person_secs_ago": round(person_secs_ago, 1),
            "fault_detected": self.fault_detected,
            "fault_message": self.fault_message,
        }
