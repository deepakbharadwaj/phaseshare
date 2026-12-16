"""Site model: a tree of electrical nodes with EVSEs and charging sessions at the leaves."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple, Union

PHASES: Tuple[str, str, str] = ("L1", "L2", "L3")

ROTATIONS: Tuple[Tuple[str, str, str], ...] = (
    ("L1", "L2", "L3"),
    ("L2", "L3", "L1"),
    ("L3", "L1", "L2"),
)


class ModelError(ValueError):
    """Raised when a site description is inconsistent."""


def parse_phases(value: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Parse "L2L3L1", "L2", ["L1", "L2", "L3"] into a tuple of grid phases."""
    if isinstance(value, str):
        text = value.replace(" ", "").replace(",", "").upper()
        if len(text) % 2 != 0:
            raise ModelError(f"cannot parse phase list {value!r}")
        parts = [text[i : i + 2] for i in range(0, len(text), 2)]
    else:
        parts = [str(p).upper() for p in value]
    for p in parts:
        if p not in PHASES:
            raise ModelError(f"unknown phase {p!r} in {value!r}")
    if len(set(parts)) != len(parts):
        raise ModelError(f"phase used twice in {value!r}")
    return tuple(parts)


def parse_time(value: Union[None, str, int, float]) -> Optional[float]:
    """ISO 8601 timestamp or epoch seconds to epoch seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


@dataclass
class Node:
    """A capacity-constrained point in the distribution tree (service, transformer, panel, circuit)."""

    id: str
    parent: Optional[str] = None
    #: Per-phase current limit in amperes (L1, L2, L3). None means unconstrained.
    limit: Optional[Tuple[float, float, float]] = None
    #: Total active power limit in kW across all phases.
    max_power_kw: Optional[float] = None
    #: Largest allowed difference in amperes between any two phase currents.
    max_imbalance: Optional[float] = None


@dataclass
class Evse:
    """A charging point. Its conductors are wired to grid phases in `rotation` order."""

    id: str
    node: str
    max_current: float
    min_current: float = 6.0
    #: Grid phase of each conductor: ("L2", "L3", "L1") means conductor 1 is on grid L2.
    rotation: Tuple[str, ...] = ("L1", "L2", "L3")

    @property
    def phases(self) -> int:
        return len(self.rotation)


@dataclass
class Session:
    """A vehicle plugged into an EVSE."""

    id: str
    evse: str
    #: Number of phases the vehicle's on-board charger uses (1, 2 or 3).
    vehicle_phases: int = 3
    #: Vehicle-side current limit in amperes per phase.
    max_current: Optional[float] = None
    #: Some vehicles need more than the EVSE minimum to start charging.
    min_current: Optional[float] = None
    #: Relative share in the fair allocation.
    weight: float = 1.0
    #: Higher priority classes are admitted first when not everyone fits.
    priority: int = 0
    energy_needed_kwh: Optional[float] = None
    arrival: Optional[float] = None
    departure: Optional[float] = None


@dataclass
class Site:
    nodes: Dict[str, Node]
    evses: Dict[str, Evse]
    #: Phase-to-neutral voltage.
    voltage: float = 230.0
    #: Granularity of setpoints sent to chargers in amperes. None for continuous.
    current_step: Optional[float] = 1.0
    _paths: Dict[str, List[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for node in self.nodes.values():
            if node.parent is not None and node.parent not in self.nodes:
                raise ModelError(f"node {node.id!r} has unknown parent {node.parent!r}")
            if node.limit is not None and (len(node.limit) != 3 or any(v < 0 for v in node.limit)):
                raise ModelError(f"node {node.id!r} limit must be three non-negative values")
        for node_id in self.nodes:
            self.path(node_id)  # raises on cycles
        for evse in self.evses.values():
            if evse.node not in self.nodes:
                raise ModelError(f"evse {evse.id!r} is attached to unknown node {evse.node!r}")
            if evse.phases not in (1, 2, 3):
                raise ModelError(f"evse {evse.id!r} must have 1 to 3 phases")
            if evse.min_current < 0 or evse.max_current < evse.min_current:
                raise ModelError(f"evse {evse.id!r} needs 0 <= min_current <= max_current")

    def path(self, node_id: str) -> List[str]:
        """Node ids from `node_id` up to its root."""
        cached = self._paths.get(node_id)
        if cached is not None:
            return cached
        out: List[str] = []
        seen = set()
        current: Optional[str] = node_id
        while current is not None:
            if current in seen:
                raise ModelError(f"cycle in node tree at {current!r}")
            seen.add(current)
            out.append(current)
            current = self.nodes[current].parent
        self._paths[node_id] = out
        return out

    def session_phases(self, session: Session) -> Tuple[str, ...]:
        """Grid phases a session draws current on."""
        evse = self.evses[session.evse]
        n = max(1, min(session.vehicle_phases, evse.phases))
        return evse.rotation[:n]

    def bounds(self, session: Session) -> Tuple[float, float]:
        """(minimum, maximum) setpoint for a session, aligned to the current step."""
        evse = self.evses[session.evse]
        lo = max(evse.min_current, session.min_current or 0.0)
        hi = evse.max_current if session.max_current is None else min(evse.max_current, session.max_current)
        if self.current_step:
            step = self.current_step
            lo = math.ceil(lo / step - 1e-9) * step
            hi = math.floor(hi / step + 1e-9) * step
        return lo, hi

    def power_kw(self, session: Session, current: float) -> float:
        return current * self.voltage * len(self.session_phases(session)) / 1000.0


def node_from_dict(d: dict) -> Node:
    limit = d.get("limit")
    if isinstance(limit, (int, float)):
        limit = (float(limit),) * 3
    elif limit is not None:
        limit = tuple(float(v) for v in limit)
    return Node(
        id=str(d["id"]),
        parent=d.get("parent"),
        limit=limit,  # type: ignore[arg-type]
        max_power_kw=d.get("max_power_kw"),
        max_imbalance=d.get("max_imbalance"),
    )


def evse_from_dict(d: dict) -> Evse:
    rotation = d.get("rotation")
    if rotation is None:
        rotation = PHASES[: int(d.get("phases", 3))]
    return Evse(
        id=str(d["id"]),
        node=str(d["node"]),
        max_current=float(d["max_current"]),
        min_current=float(d.get("min_current", 6.0)),
        rotation=parse_phases(rotation),
    )


def session_from_dict(d: dict) -> Session:
    return Session(
        id=str(d.get("id", d["evse"])),
        evse=str(d["evse"]),
        vehicle_phases=int(d.get("vehicle_phases", 3)),
        max_current=d.get("max_current"),
        min_current=d.get("min_current"),
        weight=float(d.get("weight", 1.0)),
        priority=int(d.get("priority", 0)),
        energy_needed_kwh=d.get("energy_needed_kwh"),
        arrival=parse_time(d.get("arrival")),
        departure=parse_time(d.get("departure")),
    )


def site_from_dict(d: dict) -> Site:
    return Site(
        nodes={n.id: n for n in map(node_from_dict, d["nodes"])},
        evses={e.id: e for e in map(evse_from_dict, d["evses"])},
        voltage=float(d.get("voltage", 230.0)),
        current_step=d.get("current_step", 1.0),
    )
