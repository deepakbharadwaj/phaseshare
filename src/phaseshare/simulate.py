"""Time-stepped simulation of a charging site under a given admission policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .allocate import allocate
from .model import Session, Site


@dataclass
class SessionOutcome:
    id: str
    requested_kwh: float
    delivered_kwh: float
    finished_at: Optional[float]
    #: Seconds the vehicle was present but received 0 A.
    deferred_seconds: float

    @property
    def satisfaction(self) -> float:
        return 1.0 if self.requested_kwh <= 0 else min(1.0, self.delivered_kwh / self.requested_kwh)


@dataclass
class SimulationResult:
    policy: str
    outcomes: Dict[str, SessionOutcome]
    #: Node id -> peak per-phase current over the run.
    peak_phase_load: Dict[str, Tuple[float, float, float]]
    #: Node id -> largest phase-to-phase difference seen.
    peak_imbalance: Dict[str, float]
    steps: int
    timeline: List[Dict[str, float]] = field(default_factory=list)

    @property
    def delivered_kwh(self) -> float:
        return sum(o.delivered_kwh for o in self.outcomes.values())

    @property
    def requested_kwh(self) -> float:
        return sum(o.requested_kwh for o in self.outcomes.values())

    @property
    def unmet_kwh(self) -> float:
        return sum(max(0.0, o.requested_kwh - o.delivered_kwh) for o in self.outcomes.values())

    @property
    def fully_charged(self) -> int:
        return sum(1 for o in self.outcomes.values() if o.satisfaction >= 0.999)

    @property
    def jain_index(self) -> float:
        """Jain's fairness index over per-session satisfaction (1.0 is perfectly even)."""
        xs = [o.satisfaction for o in self.outcomes.values()]
        if not xs or not any(xs):
            return 1.0
        return sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs))


def simulate(
    site: Site,
    sessions: Sequence[Session],
    start: float,
    end: float,
    step_seconds: float = 300.0,
    policy: str = "laxity",
    record_timeline: bool = False,
) -> SimulationResult:
    """Re-run the allocator every `step_seconds` and integrate delivered energy.

    A session is present from `arrival` (default: start) until `departure`
    (default: end) or until its `energy_needed_kwh` is delivered. Sessions
    without an energy request charge for as long as they are present.
    """
    if step_seconds <= 0 or end <= start:
        raise ValueError("need step_seconds > 0 and end > start")
    remaining = {s.id: (math.inf if s.energy_needed_kwh is None else float(s.energy_needed_kwh)) for s in sessions}
    outcomes = {
        s.id: SessionOutcome(s.id, float(s.energy_needed_kwh or 0.0), 0.0, None, 0.0) for s in sessions
    }
    last_served: Dict[str, float] = {}
    peak = {n: [0.0, 0.0, 0.0] for n in site.nodes}
    peak_imbalance = {n: 0.0 for n in site.nodes}
    timeline: List[Dict[str, float]] = []

    steps = 0
    t = start
    while t < end - 1e-9:
        dt = min(step_seconds, end - t)
        present = []
        for s in sessions:
            arrival = start if s.arrival is None else s.arrival
            departure = end if s.departure is None else s.departure
            if arrival <= t < departure and remaining[s.id] > 1e-9:
                energy = None if math.isinf(remaining[s.id]) else remaining[s.id]
                present.append(replace(s, energy_needed_kwh=energy))
        if present:
            result = allocate(site, present, policy=policy, now=t, last_served=last_served)
            for s in present:
                r = result.sessions[s.id]
                if r.current <= 0:
                    outcomes[s.id].deferred_seconds += dt
                    continue
                last_served[s.id] = t
                kwh = r.power_kw * dt / 3600.0
                if kwh >= remaining[s.id]:
                    outcomes[s.id].finished_at = t + dt * remaining[s.id] / kwh
                    kwh = remaining[s.id]
                remaining[s.id] -= kwh
                outcomes[s.id].delivered_kwh += kwh
            for node_id, loads in result.phase_load.items():
                for i in range(3):
                    peak[node_id][i] = max(peak[node_id][i], loads[i])
                peak_imbalance[node_id] = max(peak_imbalance[node_id], max(loads) - min(loads))
            if record_timeline:
                row: Dict[str, float] = {"t": t}
                row.update({k: v.current for k, v in result.sessions.items()})
                timeline.append(row)
        steps += 1
        t += dt

    return SimulationResult(
        policy=policy,
        outcomes=outcomes,
        peak_phase_load={n: (v[0], v[1], v[2]) for n, v in peak.items()},
        peak_imbalance=peak_imbalance,
        steps=steps,
        timeline=timeline,
    )

