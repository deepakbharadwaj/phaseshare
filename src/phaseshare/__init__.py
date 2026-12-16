"""phaseshare: three-phase-aware fair-share current allocation for EV charging sites."""

from .allocate import POLICIES, Allocation, SessionResult, allocate, build_constraints
from .fill import Constraint, FillResult, Item, progressive_fill, violations
from .model import (
    PHASES,
    ROTATIONS,
    Evse,
    ModelError,
    Node,
    Session,
    Site,
    parse_phases,
    parse_time,
    session_from_dict,
    site_from_dict,
)
from .rotation import RotationAdvice, apply_rotations, suggest_rotations
from .simulate import SessionOutcome, SimulationResult, simulate

__version__ = "0.1.0"

__all__ = [
    "PHASES",
    "POLICIES",
    "ROTATIONS",
    "Allocation",
    "Constraint",
    "Evse",
    "FillResult",
    "Item",
    "ModelError",
    "Node",
    "RotationAdvice",
    "Session",
    "SessionOutcome",
    "SessionResult",
    "SimulationResult",
    "Site",
    "allocate",
    "apply_rotations",
    "build_constraints",
    "parse_phases",
    "parse_time",
    "progressive_fill",
    "session_from_dict",
    "simulate",
    "site_from_dict",
    "suggest_rotations",
    "violations",
]
