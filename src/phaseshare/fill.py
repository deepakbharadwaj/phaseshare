"""Exact weighted progressive filling with floors, ceilings and linear constraints.

Every session k gets a value x_k(tau) = clamp(w_k * tau, lo_k, hi_k) driven by a
single "water level" tau. As tau rises, constraint usages grow piecewise
linearly. The algorithm jumps straight to the next event (a session reaching its
floor or ceiling, or a constraint reaching capacity) instead of stepping in small
increments, so the result is exact up to floating point and takes at most
O(sessions) events.

When a constraint saturates, every still-free session with a positive coefficient
in it is frozen at its current value: that constraint is the session's
bottleneck. With non-negative coefficients the result is the weighted max-min
fair allocation. Constraints with negative coefficients (phase imbalance limits)
are handled conservatively: the result is always feasible but may leave some
capacity unused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

EPS = 1e-9


@dataclass
class Constraint:
    name: str
    capacity: float
    #: Session id -> coefficient. usage = sum(coefficient * current).
    coefficients: Dict[str, float] = field(default_factory=dict)

    def usage(self, x: Mapping[str, float]) -> float:
        return sum(c * x.get(k, 0.0) for k, c in self.coefficients.items())


@dataclass
class Item:
    id: str
    weight: float
    lo: float
    hi: float


@dataclass
class FillResult:
    allocation: Dict[str, float]
    #: Session id -> name of the binding constraint, or "max" when at its own ceiling.
    bottleneck: Dict[str, str]
    #: Final water level per session (x / weight at the moment it was frozen).
    level: Dict[str, float]


def _value(item: Item, tau: float) -> float:
    return min(item.hi, max(item.lo, item.weight * tau))


def progressive_fill(items: Sequence[Item], constraints: Sequence[Constraint]) -> FillResult:
    for it in items:
        if it.weight <= 0:
            raise ValueError(f"session {it.id!r} needs a positive weight")
        if it.hi < it.lo - EPS:
            raise ValueError(f"session {it.id!r} has max below min")

    by_id = {it.id: it for it in items}
    x: Dict[str, float] = {it.id: it.lo for it in items}
    frozen: Dict[str, str] = {}
    level: Dict[str, float] = {}
    for it in items:
        if it.hi <= it.lo + EPS:
            x[it.id] = it.hi
            frozen[it.id] = "max"
            level[it.id] = it.hi / it.weight

    # Only constraints that touch at least one item matter.
    relevant = [c for c in constraints if any(k in by_id for k in c.coefficients)]
    tau = 0.0

    while len(frozen) < len(items):
        active = [it for it in items if it.id not in frozen]

        # Next instant at which some active session changes regime.
        next_bp = math.inf
        for it in active:
            for b in (it.lo / it.weight, it.hi / it.weight):
                if b > tau + EPS:
                    next_bp = min(next_bp, b)
        probe = tau + 1.0 if math.isinf(next_bp) else (tau + next_bp) / 2.0
        growing = {it.id for it in active if it.lo + EPS < it.weight * probe < it.hi - EPS}

        current = dict(x)
        for it in active:
            current[it.id] = _value(it, tau)

        # Earliest saturation among constraints whose usage is increasing.
        hit = math.inf
        hits: List[Tuple[float, Constraint]] = []
        for c in relevant:
            slope = sum(coef * by_id[k].weight for k, coef in c.coefficients.items() if k in growing)
            if slope > EPS:
                headroom = c.capacity - c.usage(current)
                t_c = tau + max(0.0, headroom) / slope
                hits.append((t_c, c))
                hit = min(hit, t_c)

        if math.isinf(hit) and math.isinf(next_bp):
            raise RuntimeError("progressive filling cannot make progress; check session bounds")

        if hit <= next_bp + EPS:
            tau = max(tau, hit)
            for it in active:
                x[it.id] = _value(it, tau)
            binding = {id(c) for t_c, c in hits if t_c <= hit + EPS * max(1.0, hit)}
            for c in relevant:
                if id(c) not in binding and c.usage(x) < c.capacity - 1e-7 * max(1.0, abs(c.capacity)):
                    continue
                for it in active:
                    if it.id not in frozen and c.coefficients.get(it.id, 0.0) > EPS:
                        frozen[it.id] = c.name
                        level[it.id] = tau
            # Sessions that reached their ceiling at the same instant.
            for it in active:
                if it.id not in frozen and it.weight * tau >= it.hi - EPS:
                    x[it.id] = it.hi
                    frozen[it.id] = "max"
                    level[it.id] = tau
        else:
            tau = next_bp
            for it in active:
                x[it.id] = _value(it, tau)
                if it.weight * tau >= it.hi - EPS:
                    x[it.id] = it.hi
                    frozen[it.id] = "max"
                    level[it.id] = tau

    return FillResult(allocation=x, bottleneck=frozen, level=level)


def violations(x: Mapping[str, float], constraints: Sequence[Constraint], tol: float = 1e-6) -> List[Tuple[str, float]]:
    """Constraints exceeded by allocation x, with the excess."""
    out = []
    for c in constraints:
        u = c.usage(x)
        if u > c.capacity + tol * max(1.0, abs(c.capacity)):
            out.append((c.name, u - c.capacity))
    return out


def first_violation(x: Mapping[str, float], constraints: Sequence[Constraint]) -> Optional[str]:
    v = violations(x, constraints)
    return v[0][0] if v else None
