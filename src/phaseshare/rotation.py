"""Phase-rotation advice for three-phase EVSEs.

Most single-phase vehicles draw on conductor 1 of the EVSE. If every EVSE on a
panel is wired L1-L2-L3, a car park full of single-phase vehicles loads only L1
and the panel trips (or the allocator throttles everyone) while L2 and L3 sit
idle. Rotating the wiring per EVSE spreads conductor 1 across the grid phases.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

from .model import PHASES, ROTATIONS, Site


@dataclass
class RotationAdvice:
    #: EVSE id -> recommended rotation.
    rotations: Dict[str, Tuple[str, ...]]
    #: Node id -> (worst single-phase concentration before, after) in amperes.
    worst_case: Dict[str, Tuple[float, float]]

    def changes(self, site: Site) -> Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        return {k: (site.evses[k].rotation, v) for k, v in self.rotations.items() if site.evses[k].rotation != v}


def _conductor1_load(site: Site, rotations: Dict[str, Tuple[str, ...]], node_id: str) -> List[float]:
    """Per-phase current if every vehicle under node_id were single-phase at full EVSE current."""
    loads = [0.0, 0.0, 0.0]
    for evse in site.evses.values():
        if node_id in site.path(evse.node):
            loads[PHASES.index(rotations[evse.id][0])] += evse.max_current
    return loads


def suggest_rotations(site: Site) -> RotationAdvice:
    """Assign rotations so that conductor 1 is spread evenly at every node.

    Single-phase EVSEs keep their phase (it is a wiring fact, not a choice).
    Three-phase EVSEs are visited from the deepest node upward, largest first,
    and each takes the rotation whose conductor 1 lands on the phase with the
    least single-phase exposure, summed over all of its ancestors. Summing over
    ancestors keeps a balanced panel from stacking onto an already loaded phase
    at the service entrance.
    """
    current = {e.id: e.rotation for e in site.evses.values()}
    proposed = dict(current)
    exposure: Dict[str, List[float]] = {n: [0.0, 0.0, 0.0] for n in site.nodes}

    fixed = [e for e in site.evses.values() if e.phases != 3]
    flexible = [e for e in site.evses.values() if e.phases == 3]
    for e in fixed:
        for n in site.path(e.node):
            exposure[n][PHASES.index(e.rotation[0])] += e.max_current

    flexible.sort(key=lambda e: (-len(site.path(e.node)), -e.max_current, e.id))
    for e in flexible:
        path = site.path(e.node)

        def cost(rot: Tuple[str, ...]) -> Tuple[float, ...]:
            i = PHASES.index(rot[0])
            # Lexicographic: the nearest node matters most, then its ancestors.
            return tuple(exposure[n][i] for n in path) + (0.0 if rot == e.rotation else 1e-6,)

        best = min(ROTATIONS, key=cost)
        proposed[e.id] = best
        for n in path:
            exposure[n][PHASES.index(best[0])] += e.max_current

    worst = {}
    for node_id in site.nodes:
        before = max(_conductor1_load(site, current, node_id))
        after = max(_conductor1_load(site, proposed, node_id))
        worst[node_id] = (before, after)
    return RotationAdvice(rotations=proposed, worst_case=worst)


def apply_rotations(site: Site, rotations: Dict[str, Tuple[str, ...]]) -> Site:
    """A copy of `site` with the given EVSE rotations."""
    evses = {k: replace(e, rotation=rotations.get(k, e.rotation)) for k, e in site.evses.items()}
    return Site(nodes=dict(site.nodes), evses=evses, voltage=site.voltage, current_step=site.current_step)
