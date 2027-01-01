"""Daytime admission and exit timing for one metered walking area."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ViewRequests:
    # Only continuous occupancy by a previously admitted track can ignore
    # lamp glare. IDs in these sets live in memory until the track leaves.
    present: set = field(default_factory=set)
    admitted: set = field(default_factory=set)
    first_low: Optional[float] = None

    def update(self, *, snapshot, sources, eligible_since, sample, relay_off,
               now, hold, deadline, owner, prediction):
        """Return (occupied, deadline, event ID) for this view alone."""
        eligible = eligible_since is not None
        active = [oid for source in sources for oid in snapshot.tracks_by_view.get(source, ())]
        if not eligible:
            self.first_low = None
        elif self.first_low is None:
            self.first_low = sample
        confirmed = eligible and sample is not None and sample > self.first_low

        if relay_off:
            # An old timer cannot reopen a circuit in daylight. During a
            # cooldown, retain the request only while its meter still qualifies.
            self.admitted.clear()
            if not eligible:
                deadline = 0

        for source, oid, exited in snapshot.departures:
            if source not in sources:
                continue
            # A short crossing may start and end between controller cycles.
            short_visit = oid not in self.present and eligible and exited >= eligible_since
            if (oid in self.admitted or short_visit) and exited + hold >= deadline:
                deadline, owner = exited + hold, oid
            self.admitted.discard(oid)
            self.present.discard(oid)

        self.admitted.intersection_update(active)
        for oid in active:
            # An arrival can use the current frame immediately. An existing
            # bright track needs two distinct low samples before admission.
            if eligible and (oid not in self.present or confirmed or
                             (owner == oid and deadline > now)):
                self.admitted.add(oid)
        self.present = set(active)

        if self.admitted:
            # Prefer the current owner while still present. Never attribute
            # occupancy to a track which already left this shared view.
            if owner not in self.admitted:
                owner = next(oid for oid in active if oid in self.admitted)
            return True, now + hold, owner
        if prediction and prediction["at"] + hold > deadline:
            return False, prediction["at"] + hold, prediction.get("event_id")
        return False, deadline, owner
