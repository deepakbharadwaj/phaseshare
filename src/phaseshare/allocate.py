"""Turn a site and its sessions into per-session current setpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .fill import Constraint, Item, progressive_fill, violations
from .model import PHASES, ModelError, Session, Site

POLICIES = ("priority", "fifo", "laxity", "round-robin")


def build_constraints(site: Site, sessions: Sequence[Session]) -> List[Constraint]:
    """Linear constraints over session currents (amperes per phase)."""
    constraints: List[Constraint] = []
    under: Dict[str, List[Session]] = {node_id: [] for node_id in site.nodes}
    for s in sessions:
        for node_id in site.path(site.evses[s.evse].node):
            under[node_id].append(s)

    for node_id, node in site.nodes.items():
        members = under[node_id]
        if not members:
            continue
        phases_of = {s.id: site.session_phases(s) for s in members}
        if node.limit is not None:
            for p, cap in zip(PHASES, node.limit):
                coeffs = {s.id: 1.0 for s in members if p in phases_of[s.id]}
                if coeffs:
                    constraints.append(Constraint(f"{node_id}/{p}", float(cap), coeffs))
        if node.max_power_kw is not None:
            coeffs = {s.id: site.voltage * len(phases_of[s.id]) / 1000.0 for s in members}
            constraints.append(Constraint(f"{node_id}/kW", float(node.max_power_kw), coeffs))
        if node.max_imbalance is not None:
            for p in PHASES:
                for q in PHASES:
                    if p == q:
                        continue
                    coeffs = {}
                    for s in members:
                        c = (1.0 if p in phases_of[s.id] else 0.0) - (1.0 if q in phases_of[s.id] else 0.0)
                        if c:
                            coeffs[s.id] = c
                    if coeffs:
                        constraints.append(Constraint(f"{node_id}/imbalance {p}-{q}", float(node.max_imbalance), coeffs))
    return constraints


@dataclass
class SessionResult:
    id: str
    evse: str
    current: float
    phases: Tuple[str, ...]
    power_kw: float
    status: str  # "charging" or "deferred"
    #: Why the session got what it got: a constraint name, "max", or a deferral reason.
    reason: str


@dataclass
class Allocation:
    sessions: Dict[str, SessionResult]
    #: Constraint name -> (usage, capacity).
    constraints: Dict[str, Tuple[float, float]]
    #: Node id -> per-phase current (L1, L2, L3).
    phase_load: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)

    def current(self, session_id: str) -> float:
        return self.sessions[session_id].current

    def total_power_kw(self) -> float:
        return sum(r.power_kw for r in self.sessions.values())


def laxity_hours(site: Site, s: Session, now: Optional[float]) -> float:
    """Slack before the session can no longer finish even at full speed. Lower is more urgent."""
    if now is None or s.departure is None or s.energy_needed_kwh is None:
        return math.inf
    _, hi = site.bounds(s)
    max_kw = site.power_kw(s, hi)
    needed_h = math.inf if max_kw <= 0 else s.energy_needed_kwh / max_kw
    return (s.departure - now) / 3600.0 - needed_h


def admission_order(
    site: Site,
    sessions: Sequence[Session],
    policy: str = "priority",
    now: Optional[float] = None,
    last_served: Optional[Mapping[str, float]] = None,
) -> List[Session]:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {', '.join(POLICIES)}")
    last_served = last_served or {}
    arrival = lambda s: s.arrival if s.arrival is not None else -math.inf  # noqa: E731

    def key(s: Session):
        if policy == "fifo":
            return (arrival(s), s.id)
        if policy == "laxity":
            return (-s.priority, laxity_hours(site, s, now), arrival(s), s.id)
        if policy == "round-robin":
            return (-s.priority, last_served.get(s.id, -math.inf), arrival(s), s.id)
        return (-s.priority, -s.weight, arrival(s), s.id)

    return sorted(sessions, key=key)


def _round_down(x: Dict[str, float], step: float) -> Dict[str, float]:
    return {k: math.floor(v / step + 1e-9) * step for k, v in x.items()}


def _repair(x: Dict[str, float], lo: Mapping[str, float], constraints: Sequence[Constraint], step: float) -> None:
    """Fix the rare violation that rounding introduces in constraints with negative coefficients."""
    for _ in range(10_000):
        broken = violations(x, constraints)
        if not broken:
            return
        name = broken[0][0]
        c = next(c for c in constraints if c.name == name)
        reducible = [k for k, coef in c.coefficients.items() if coef > 0 and x.get(k, 0.0) - step >= lo[k] - 1e-9]
        if not reducible:
            raise RuntimeError(f"cannot repair constraint {name} after rounding")
        k = max(reducible, key=lambda k: x[k])
        x[k] -= step


def _top_up(
    x: Dict[str, float],
    items: Mapping[str, Item],
    constraints: Sequence[Constraint],
    step: float,
    reasons: Dict[str, str],
) -> None:
    """Hand out capacity lost to rounding, one step at a time, lowest normalised share first."""
    touching: Dict[str, List[Constraint]] = {k: [] for k in items}
    for c in constraints:
        for k in c.coefficients:
            if k in touching:
                touching[k].append(c)
    usage = {c.name: c.usage(x) for c in constraints}
    changed = True
    while changed:
        changed = False
        for k in sorted(items, key=lambda k: (x[k] / items[k].weight, k)):
            if x[k] + step > items[k].hi + 1e-9:
                continue
            ok = all(usage[c.name] + c.coefficients[k] * step <= c.capacity + 1e-9 for c in touching[k])
            if ok:
                x[k] += step
                for c in touching[k]:
                    usage[c.name] += c.coefficients[k] * step
                if x[k] >= items[k].hi - 1e-9:
                    reasons[k] = "max"
                changed = True
                break


def allocate(
    site: Site,
    sessions: Iterable[Session],
    policy: str = "priority",
    now: Optional[float] = None,
    last_served: Optional[Mapping[str, float]] = None,
) -> Allocation:
    """Weighted max-min fair setpoints that respect every node, phase and EVSE limit.

    Sessions that cannot all be given their minimum current are admitted greedily
    in `policy` order; the rest are deferred at 0 A, because an EVSE cannot
    charge below its minimum (6 A under IEC 61851-1).
    """
    sessions = list(sessions)
    seen_evse: Dict[str, str] = {}
    for s in sessions:
        if s.evse not in site.evses:
            raise ModelError(f"session {s.id!r} refers to unknown evse {s.evse!r}")
        if s.evse in seen_evse:
            raise ModelError(f"sessions {seen_evse[s.evse]!r} and {s.id!r} share evse {s.evse!r}")
        seen_evse[s.evse] = s.id

    constraints = build_constraints(site, sessions)
    bounds = {s.id: site.bounds(s) for s in sessions}
    reasons: Dict[str, str] = {}

    admitted: List[Session] = []
    floors: Dict[str, float] = {}
    for s in admission_order(site, sessions, policy, now, last_served):
        lo, hi = bounds[s.id]
        if hi < lo - 1e-9 or hi <= 0:
            reasons[s.id] = "deferred: vehicle maximum is below the EVSE minimum"
            continue
        trial = dict(floors)
        trial[s.id] = lo
        broken = violations(trial, constraints)
        if broken:
            reasons[s.id] = f"deferred: minimum current does not fit {broken[0][0]}"
            continue
        floors[s.id] = lo
        admitted.append(s)

    items = {s.id: Item(s.id, s.weight, *bounds[s.id]) for s in admitted}
    fill = progressive_fill(list(items.values()), constraints)
    x = dict(fill.allocation)
    reasons.update(fill.bottleneck)

    step = site.current_step
    if step:
        x = _round_down(x, step)
        _repair(x, {k: it.lo for k, it in items.items()}, constraints, step)
        _top_up(x, items, constraints, step, reasons)

    results: Dict[str, SessionResult] = {}
    for s in sessions:
        current = x.get(s.id, 0.0)
        results[s.id] = SessionResult(
            id=s.id,
            evse=s.evse,
            current=round(current, 6),
            phases=site.session_phases(s),
            power_kw=round(site.power_kw(s, current), 6),
            status="charging" if s.id in items else "deferred",
            reason=reasons.get(s.id, ""),
        )

    usage = {c.name: (round(c.usage(x), 6), c.capacity) for c in constraints}
    phase_load: Dict[str, Tuple[float, float, float]] = {}
    for node_id in site.nodes:
        loads = [0.0, 0.0, 0.0]
        for s in sessions:
            if node_id in site.path(site.evses[s.evse].node):
                for p in site.session_phases(s):
                    loads[PHASES.index(p)] += x.get(s.id, 0.0)
        phase_load[node_id] = (round(loads[0], 6), round(loads[1], 6), round(loads[2], 6))
    return Allocation(sessions=results, constraints=usage, phase_load=phase_load)
