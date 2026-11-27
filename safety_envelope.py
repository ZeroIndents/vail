"""Two-condition safety policy and independent switch actuation.

Staircase (Output 1) — day/night policy from ``plan.md``:

======================  =================  ==========================================
Luma state              Person             Action
======================  =================  ==========================================
night (sun/schedule)    any                ON, unconditional
consensus DARK (>=2)    any                ON, unconditional safety floor
DIM / DARK (not 2/3)    yes                ON, held by the occupancy timer
BRIGHT                  any                OFF
DIM / DARK (not 2/3)    no                 OFF
======================  =================  ==========================================

Entrance (Output 0) runs its own actuator and its own rule (``night_only`` initially),
so it can never be switched by staircase logic by accident.

The policy is deliberately pure: ``evaluate`` reads cached HA states and returns
decisions; ``actuate`` performs the service calls, honours per-switch cooldowns, then
verifies the relay actually changed and that turning the staircase on really brightened
the scene ("Model D").
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

from light_index_engine import CameraAssessment
from person_tracker import PersonState
from solar_anchor import SolarAnchorState

ON = "on"
OFF = "off"


@dataclass
class SwitchDecision:
    name: str
    entity_id: str
    desired_state: str
    current_state: str
    mode: str
    reason: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "entity_id": self.entity_id,
            "desired_state": self.desired_state,
            "current_state": self.current_state,
            "mode": self.mode,
            "reason": self.reason,
        }


@dataclass
class _PendingCommand:
    target: str
    deadline: float


class SwitchActuator:
    """One Home Assistant switch entity with cooldown, verification and fault state."""

    def __init__(
        self,
        hass_url: str,
        headers: Dict[str, str],
        session: requests.Session,
        entity_id: str,
        name: str,
        cooldown_seconds: float = 5.0,
        post_verify_seconds: float = 15.0,
    ):
        self.hass_url = hass_url.rstrip("/")
        self.headers = headers
        self.session = session
        self.entity_id = entity_id
        self.name = name
        self.cooldown_seconds = float(cooldown_seconds)
        self.post_verify_seconds = float(post_verify_seconds)

        self.state = "unknown"
        self.last_command_time = 0.0
        self.last_error = ""
        self.fault = ""
        self._pending: Optional[_PendingCommand] = None

    def refresh(self) -> str:
        # A freshly commanded relay may still be propagating in HA/Shelly; reading now
        # would revert the optimistic state and corrupt Model D bulb subtraction.
        if self._pending is not None and time.time() < self._pending.deadline:
            return self.state
        try:
            resp = self.session.get(
                f"{self.hass_url}/api/states/{self.entity_id}",
                headers=self.headers,
                timeout=1.5,
            )
            if resp.status_code == 200:
                self.state = resp.json().get("state", "unknown")
                self.last_error = ""
        except Exception as exc:
            self.last_error = str(exc)
        return self.state

    def in_cooldown(self, now: float) -> bool:
        return (now - self.last_command_time) < self.cooldown_seconds

    def command(self, target: str, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        service = "turn_on" if target == ON else "turn_off"
        try:
            resp = self.session.post(
                f"{self.hass_url}/api/services/switch/{service}",
                headers=self.headers,
                json={"entity_id": self.entity_id},
                timeout=1.5,
            )
            if resp.status_code not in (200, 201):
                self.last_error = f"HTTP {resp.status_code}"
                self.fault = f"{self.name}: command failed ({self.last_error})"
                return False
        except Exception as exc:
            self.last_error = str(exc)
            self.fault = f"{self.name}: command failed ({exc})"
            return False

        self.state = target  # optimistic until verification refresh
        self.last_command_time = now
        self._pending = _PendingCommand(target=target, deadline=now + self.post_verify_seconds)
        return True

    def verify(self, now: Optional[float] = None) -> Optional[str]:
        """Return a fault message if a pending command did not take effect."""
        if self._pending is None:
            return None
        now = time.time() if now is None else now
        if now < self._pending.deadline:
            return None
        target = self._pending.target
        self._pending = None
        state = self.refresh()
        if state != target:
            self.fault = f"{self.name}: expected '{target}' after command, entity reports '{state}'"
            return self.fault
        self.fault = ""
        return None


class SafetyEnvelope:
    def __init__(
        self,
        hass_url: str,
        hass_token: str,
        switches: Dict[str, dict],
        occupancy_hold_seconds: float = 120.0,
        cooldown_seconds: float = 5.0,
        post_verify_seconds: float = 15.0,
        evening_on_hour: int = 17,
        evening_on_minute: int = 30,
        morning_off_hour: int = 6,
        morning_off_minute: int = 15,
        entrance_rule: str = "night_only",
        min_model_confidence: float = 0.6,
    ):
        self.hass_url = hass_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {hass_token}",
            "Content-Type": "application/json",
        }
        self.session = requests.Session()
        self.occupancy_hold_seconds = float(occupancy_hold_seconds)
        self.entrance_rule = entrance_rule
        self.min_model_confidence = float(min_model_confidence)

        self.evening_on_min = evening_on_hour * 60 + evening_on_minute
        self.morning_off_min = morning_off_hour * 60 + morning_off_minute

        stair_cfg = switches.get("staircase", {})
        entrance_cfg = switches.get("entrance", {})
        self.staircase = SwitchActuator(
            self.hass_url,
            self.headers,
            self.session,
            entity_id=stair_cfg.get(
                "entity_id", "switch.demo_output_1"
            ),
            name=stair_cfg.get("name", "Staircase Lights"),
            cooldown_seconds=cooldown_seconds,
            post_verify_seconds=post_verify_seconds,
        )
        self.entrance = SwitchActuator(
            self.hass_url,
            self.headers,
            self.session,
            entity_id=entrance_cfg.get(
                "entity_id", "switch.demo_output_0"
            ),
            name=entrance_cfg.get("name", "Entrance Lights"),
            cooldown_seconds=cooldown_seconds,
            post_verify_seconds=post_verify_seconds,
        )

        # Model D verification of the staircase light.
        self._pre_command_luma = 0.0
        self._luma_verify_deadline = 0.0
        self._luma_verify_pending = False
        self.luma_fault = ""

        self.refresh_states()

    # ----------------------------------------------------------------- state

    @property
    def staircase_is_on(self) -> bool:
        return self.staircase.state == ON

    def refresh_states(self) -> Dict[str, str]:
        return {
            "staircase": self.staircase.refresh(),
            "entrance": self.entrance.refresh(),
        }

    def is_night_period(self, now: float, solar: SolarAnchorState) -> bool:
        lt = time.localtime(now)
        current_minute = lt.tm_hour * 60 + lt.tm_min
        time_says_night = (current_minute >= self.evening_on_min) or (
            current_minute < self.morning_off_min
        )
        # Never trust stale solar telemetry: its fallback is "below horizon", which
        # would light the building in broad daylight during an HA outage.
        solar_ok = bool(getattr(solar, "data_available", True))
        solar_says_night = solar_ok and (
            solar.is_sun_below_horizon or solar.sun_elevation <= 0.0 or solar.is_night
        )
        return time_says_night or solar_says_night

    def evaluate_outage(
        self, solar: SolarAnchorState, now: Optional[float] = None
    ) -> Optional[Dict[str, SwitchDecision]]:
        """Blind-mode decision when no staircase camera produced a frame.

        Night is unconditional, so a total camera outage must not leave the stairs
        dark. During daylight the caller keeps the current state instead.
        """
        now = time.time() if now is None else now
        if not self.is_night_period(now, solar):
            return None
        reason = "Night mode with no camera data: unconditional safety lighting"
        return {
            "staircase": SwitchDecision(
                name=self.staircase.name,
                entity_id=self.staircase.entity_id,
                desired_state=ON,
                current_state=self.staircase.state,
                mode="NIGHT_OUTAGE",
                reason=reason,
            ),
            "entrance": SwitchDecision(
                name=self.entrance.name,
                entity_id=self.entrance.entity_id,
                desired_state=ON,
                current_state=self.entrance.state,
                mode="NIGHT_OUTAGE",
                reason=reason,
            ),
        }

    # --------------------------------------------------------------- policy

    def evaluate(
        self,
        camera_states: Dict[str, CameraAssessment],
        predictions: Dict[str, Any],
        person: PersonState,
        solar: SolarAnchorState,
        outdoor: Any = None,
        now: Optional[float] = None,
    ) -> Dict[str, SwitchDecision]:
        """Pure policy: map camera/ML/person/solar state to per-switch decisions."""
        now = time.time() if now is None else now
        is_night = self.is_night_period(now, solar)
        assessments = [a for a in camera_states.values() if a is not None]

        labels = []
        for key, assessment in camera_states.items():
            if assessment is None:
                continue
            prediction = predictions.get(key)
            if prediction is None:
                prediction = predictions.get(assessment.camera_id)
            label = getattr(prediction, "label", prediction)
            confidence = getattr(prediction, "confidence", None)
            source = getattr(prediction, "source", None)
            if (
                label
                and source == "model"
                and isinstance(confidence, (int, float))
                and confidence < self.min_model_confidence
            ):
                # An uncertain model vote must not outrank the measured luma state.
                label = None
            if not label:
                # No ML verdict (model + fallback both missing): use measured luma state.
                label = "DARK" if assessment.is_dark else ("DIM" if assessment.is_dim else "BRIGHT")
            labels.append(str(label))

        dark_votes = sum(1 for label in labels if label == "DARK")
        dim_votes = sum(1 for label in labels if label == "DIM")
        bright_votes = sum(1 for label in labels if label == "BRIGHT")
        required_votes = min(2, max(1, len(labels)))
        consensus_dark = dark_votes >= required_votes
        all_bright = bool(labels) and bright_votes == len(labels)
        measured_all_bright = bool(assessments) and all(
            getattr(a, "is_bright", False) for a in assessments
        )

        if is_night:
            stair_reason = "Night mode: unconditional lighting until sunrise"
            stair_state = ON
            stair_mode = "NIGHT_FULL_TIME"
        elif consensus_dark:
            stair_state = ON
            stair_mode = "SAFETY_DARK"
            stair_reason = (
                f"Consensus DARK ({dark_votes}/{len(labels)} cameras): safety floor, "
                "lights on regardless of occupancy"
            )
        elif person.is_present and (dark_votes > 0 or dim_votes > 0):
            stair_state = ON
            stair_mode = "OCCUPANCY"
            stair_reason = (
                f"Dim/dark ({dim_votes} DIM, {dark_votes} DARK) and person present "
                f"(last seen {person.seconds_since_last:.0f}s ago on {person.active_camera or 'n/a'})"
            )
        else:
            stair_state = OFF
            stair_mode = "DAY_IDLE"
            if all_bright or measured_all_bright:
                stair_reason = "Daylight adequate on all staircase cameras"
            elif person.is_present:
                stair_reason = "Person present but staircase is bright; no light needed"
            else:
                stair_reason = "Dim stairwell but unoccupied; saving power"

        stair_decision = SwitchDecision(
            name=self.staircase.name,
            entity_id=self.staircase.entity_id,
            desired_state=stair_state,
            current_state=self.staircase.state,
            mode=stair_mode,
            reason=stair_reason,
        )

        if self.entrance_rule == "follow_staircase":
            entrance_state = stair_state
            entrance_reason = f"Following staircase decision ({stair_mode})"
        else:  # night_only
            entrance_state = ON if is_night else OFF
            entrance_reason = (
                "Night-only rule: on until sunrise"
                if is_night
                else "Night-only rule: off during daylight"
            )

        entrance_decision = SwitchDecision(
            name=self.entrance.name,
            entity_id=self.entrance.entity_id,
            desired_state=entrance_state,
            current_state=self.entrance.state,
            mode="NIGHT_ONLY" if self.entrance_rule != "follow_staircase" else "FOLLOW",
            reason=entrance_reason,
        )
        return {"staircase": stair_decision, "entrance": entrance_decision}

    # ------------------------------------------------------------ actuation

    def actuate(
        self,
        decisions: Dict[str, SwitchDecision],
        luma_now: float,
        dry_run: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Apply decisions, respecting cooldowns; returns per-switch results."""
        now = time.time() if now is None else now
        results: Dict[str, Any] = {}

        for key, actuator in (("staircase", self.staircase), ("entrance", self.entrance)):
            decision = decisions[key]
            target = decision.desired_state
            changed = target != actuator.state
            applied = False

            if not changed:
                results[key] = {"command": None, "applied": False, "reason": "already in state"}
                continue
            if actuator.in_cooldown(now):
                results[key] = {"command": None, "applied": False, "reason": "cooldown"}
                continue
            if dry_run:
                results[key] = {"command": target, "applied": False, "reason": "dry run"}
                continue

            applied = actuator.command(target, now)
            decision.current_state = actuator.state
            results[key] = {"command": target, "applied": applied, "reason": ""}

            if applied and key == "staircase" and target == ON:
                self._pre_command_luma = luma_now
                self._luma_verify_deadline = now + actuator.post_verify_seconds
                self._luma_verify_pending = True
                self.luma_fault = ""
            elif key == "staircase" and target == OFF and not dry_run:
                # Turning off inside the verification window must cancel the optical
                # check, otherwise the drop in luma is reported as a bulb fault.
                self._luma_verify_pending = False
                self.luma_fault = ""

        return results

    def check_verification(
        self, luma_now: Optional[float] = None, now: Optional[float] = None
    ) -> List[str]:
        """Return fault messages for switches/lights that did not respond.

        Pass ``luma_now=None`` when no camera data is available: the optical Model D
        check cannot be judged blind, so its pending check is dropped.
        """
        now = time.time() if now is None else now
        faults: List[str] = []

        for actuator in (self.staircase, self.entrance):
            fault = actuator.verify(now)
            if fault:
                faults.append(fault)

        if luma_now is None:
            self._luma_verify_pending = False
        elif self._luma_verify_pending and now >= self._luma_verify_deadline:
            self._luma_verify_pending = False
            gain = luma_now - self._pre_command_luma
            if gain < 0.03:
                self.luma_fault = (
                    "Model D: staircase switched ON but scene luma did not increase "
                    f"(gain={gain:+.3f}) - check bulbs/relay"
                )
                faults.append(self.luma_fault)
            else:
                self.luma_fault = ""

        return faults

    def fault_status(self) -> Dict[str, Any]:
        messages = [m for m in (self.staircase.fault, self.entrance.fault, self.luma_fault) if m]
        return {"fault_detected": bool(messages), "fault_message": "; ".join(messages)}
