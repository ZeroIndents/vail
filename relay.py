"""Home Assistant switch actuation with cooldown, verification and manual-change detection.

Adapted from ``SwitchActuator`` in the old ``safety_envelope.py``. One change: a state
seen in HA that differs from what this daemon last commanded, and is not explained by
a pending command, is reported as a *manual change* so the controller can respect it.
"""

import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import requests

ON, OFF = "on", "off"


@dataclass
class _Pending:
    target: str
    deadline: float


class Relay:
    def __init__(
        self,
        hass_url: str,
        token: str,
        entity_id: str,
        name: str,
        cooldown: float = 5.0,
        verify_seconds: float = 15.0,
        timeout: float = 2.0,
        session: Optional[requests.Session] = None,
        clock: Callable[[], float] = time.time,
    ):
        self.url = hass_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.entity_id = entity_id
        self.name = name
        self.cooldown = cooldown
        self.verify_seconds = verify_seconds
        self.timeout = timeout
        self.session = session or requests.Session()
        self.clock = clock

        self.state = "unknown"
        self.last_known = "unknown"   # last ON/OFF actually observed or commanded
        self.expected: Optional[str] = None    # what we last commanded successfully
        self.last_command_at = 0.0
        self.manual_change_at: Optional[float] = None
        self.fault = ""
        self.last_error = ""
        self._pending: Optional[_Pending] = None

    def refresh(self) -> str:
        """Read the entity from HA and reconcile it with any pending command.

        While a command is pending, a state equal to the target confirms it at once.
        A different state is "still propagating" until ``verify_seconds`` pass, and only
        then a fault. A change seen with nothing pending is a manual change, so a user
        flipping the switch right after a command is recognised as soon as the command
        has been confirmed.
        """
        now = self.clock()
        try:
            resp = self.session.get(
                f"{self.url}/api/states/{self.entity_id}", headers=self.headers, timeout=self.timeout
            )
        except Exception as exc:
            self.last_error = str(exc)
            return self.state
        if resp.status_code != 200:
            self.last_error = f"HTTP {resp.status_code}"
            return self.state
        self.last_error = ""
        new_state = str(resp.json().get("state", "unknown"))

        pending = self._pending
        if pending is not None:
            if new_state == pending.target:
                self._pending = None
                self.fault = ""
                self.state = new_state
                self.expected = new_state
            elif now >= pending.deadline:
                self._pending = None
                self.fault = f"{self.name}: commanded '{pending.target}', HA reports '{new_state}'"
                self.state = new_state
            return self.state

        if new_state in (ON, OFF):
            if self.last_known in (ON, OFF) and new_state != self.last_known:
                # Changed without us: wall switch, HA app, or another automation.
                # Compared with the last *known* state so an "unavailable" blip in
                # between is not mistaken for a manual change.
                self.manual_change_at = now
            self.last_known = new_state
            self.expected = new_state
        self.state = new_state
        return self.state

    @property
    def reliable_state(self) -> str:
        return self.state if self.state in (ON, OFF) and not self.last_error else "unknown"

    def in_cooldown(self) -> bool:
        return self.clock() - self.last_command_at < self.cooldown

    def manual_active(self, window: float) -> bool:
        return self.manual_change_at is not None and self.clock() - self.manual_change_at < window

    def command(self, target: str) -> bool:
        now = self.clock()
        service = "turn_on" if target == ON else "turn_off"
        self.last_command_at = now          # also backs off retries after a failure
        self.manual_change_at = None
        # Pending from the moment we send: a timed-out request may still have been
        # executed by HA, and must then be reconciled, not mistaken for a manual change.
        self._pending = _Pending(target, now + self.verify_seconds)
        try:
            resp = self.session.post(
                f"{self.url}/api/services/switch/{service}",
                headers=self.headers,
                json={"entity_id": self.entity_id},
                timeout=self.timeout,
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.fault = f"{self.name}: command may have failed ({exc})"
            return False
        if resp.status_code not in (200, 201):
            self._pending = None
            self.last_error = f"HTTP {resp.status_code}"
            self.fault = f"{self.name}: command failed (HTTP {resp.status_code})"
            return False
        self.state = target
        self.last_known = target
        self.expected = target
        return True

    def as_dict(self) -> Dict[str, object]:
        return {
            "state": self.state,
            "fault": self.fault,
            "last_error": self.last_error,
            "manual_change_at": self.manual_change_at,
        }
