# phaseshare

[![CI](https://github.com/deepakbharadwaj/phaseshare/actions/workflows/ci.yml/badge.svg)](https://github.com/deepakbharadwaj/phaseshare/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Fair, three-phase-aware current allocation for EV charging sites.** Given a tree of
electrical capacity (service entrance, transformer, panels, circuits) and the vehicles
plugged in right now, `phaseshare` computes the current setpoint for every charger so
that no phase of any node is overloaded, every vehicle that charges gets at least the
minimum current its charger needs, and the remaining capacity is shared by weighted
max-min fairness. Each setpoint comes with the name of the constraint that limited it.

Pure Python, no dependencies, Python 3.10 or later.

```
$ phaseshare simulate examples/parkade.json --compare
policy       delivered kWh  unmet kWh  fully charged  Jain fairness  peak phase A
-----------  -------------  ---------  -------------  -------------  ------------
priority             291.8      147.2           5/12          0.859          63.0
fifo                 291.8      147.2           5/12          0.859          63.0
laxity               291.8      147.2           5/12          0.871          63.0
round-robin          291.8      147.2           5/12          0.867          63.0

$ phaseshare simulate examples/parkade.json --compare --rotate
policy       delivered kWh  unmet kWh  fully charged  Jain fairness  peak phase A
-----------  -------------  ---------  -------------  -------------  ------------
priority             431.9        7.1          10/12          0.999          63.0
fifo                 431.9        7.1          10/12          0.999          63.0
laxity               431.9        7.1          10/12          0.999          63.0
round-robin          431.9        7.1          10/12          0.999          63.0
```

Same building, same 63 A service, same twelve vehicles overnight. The only change in
the second run is the phase rotation of nine chargers, as suggested by
`phaseshare rotations`. Unmet energy drops from 147 kWh to 7 kWh.

## The problem

Most load-management code treats a site as one number: "the building has 100 kW, split
it between the cars". Real sites do not fail that way. They trip a breaker on one phase
of one panel. Four things make the real problem hard:

1. **Phases are separate resources.** A single-phase vehicle on a three-phase charger
   loads one phase only. Twelve such vehicles on chargers all wired L1-L2-L3 put the
   whole car park on L1 while L2 and L3 sit idle. A per-kW allocator either trips L1 or
   throttles everyone to protect it.
2. **Capacity is nested.** A circuit sits under a panel, under a transformer, under the
   service entrance. A session is limited by the tightest of all of them, per phase,
   and different sessions hit different bottlenecks.
3. **The feasible set has a hole at zero.** IEC 61851-1 pilot signalling cannot command
   less than 6 A. A session is either off or at least 6 A, so the problem is not convex.
   Splitting 10 A between two cars as 5 A each delivers nothing; the right answer is
   10 A to one car and a fair rule for who waits.
4. **Phase imbalance can be a constraint in itself.** Some sites and grid codes cap the
   difference between phase currents. That constraint has negative coefficients: adding
   current on L2 *relieves* an L1-L2 imbalance.

## How it works

**Constraints.** The site becomes a set of linear constraints over session currents
(amperes per phase): one per node and phase (`panel-P1/L1`), optional total power per
node (`service/kW`), and optional pairwise imbalance limits (`panel-P1/imbalance L1-L2`).
A session's coefficients come from which grid phases its current actually flows on:
the EVSE's wiring rotation, truncated to the number of phases the vehicle uses.

**Admission.** Sessions are ordered by policy (`priority`, `fifo`, `laxity` or
`round-robin`) and admitted greedily while everyone admitted can still get their
minimum current. A session that does not fit is deferred at 0 A with the name of the
constraint that blocked it. `laxity` ranks by how much slack a session has before it
can no longer finish by its departure time at full speed; `round-robin` rotates the
waiting session so nobody is starved.

**Exact progressive filling.** Admitted sessions are filled by a single water level
τ: each session gets `clamp(weight × τ, min, max)`. Usage of every constraint is then
piecewise linear in τ, so instead of creeping up in small steps the algorithm jumps
straight to the next event: a session reaching its floor or ceiling, or a constraint
saturating. Sessions in a saturated constraint are frozen and that constraint is
recorded as their bottleneck. This terminates after at most a few events per session
and gives the weighted max-min fair allocation for the capacity constraints. Imbalance
constraints are handled conservatively: always respected, occasionally leaving a
little capacity unused.

**Integer setpoints.** Chargers take whole amperes (configurable with
`current_step`). Rounding every setpoint down would waste up to one ampere per session,
so after rounding a top-up pass hands the lost capacity back one step at a time to the
sessions with the lowest normalised share, re-checking every constraint.

**Rotation advice.** `suggest_rotations` assigns each three-phase charger the wiring
rotation that spreads conductor 1 (where single-phase vehicles draw) across the grid
phases, working from the deepest panel upward and keeping single-phase chargers fixed.

## Quick start

```bash
pip install git+https://github.com/deepakbharadwaj/phaseshare.git

phaseshare allocate  examples/parkade.json --at 2026-03-02T21:00:00Z --policy laxity
phaseshare rotations examples/parkade.json
phaseshare simulate  examples/parkade.json --compare [--rotate]
```

```
$ phaseshare allocate examples/parkade.json --at 2026-03-02T21:00:00Z --policy laxity
session    evse   A    phases  kW    status    limited by
---------  -----  ---  ------  ----  --------  ---------------------------------------------------------------
car-P1-01  P1-01  7.0  L1      1.61  charging  service/L1
car-P1-02  P1-02  7.0  L1L2L3  4.83  charging  service/L1
car-P1-04  P1-04  0.0  L1      0.00  deferred  deferred: minimum current does not fit panel-P1/imbalance L1-L2
car-P1-05  P1-05  0.0  L1L2L3  0.00  deferred  deferred: minimum current does not fit service/L1
...
node      phase  load A  limit A
--------  -----  ------  -------  --------------------
service   L1       63.0     63.0  ████████████████████
service   L2       25.0     63.0  ████████············
service   L3       25.0     63.0  ████████············
```

## Library use

```python
from phaseshare import Evse, Node, Session, Site, allocate, parse_phases

site = Site(
    nodes={
        "service": Node("service", limit=(63, 63, 63), max_power_kw=40),
        "panel": Node("panel", parent="service", limit=(50, 50, 50), max_imbalance=20),
    },
    evses={
        "A": Evse("A", "panel", max_current=32, rotation=parse_phases("L1L2L3")),
        "B": Evse("B", "panel", max_current=32, rotation=parse_phases("L2L3L1")),
    },
    voltage=230,
    current_step=1,
)

result = allocate(
    site,
    [
        Session("car-1", "A", vehicle_phases=1, energy_needed_kwh=20, departure=1_772_500_000),
        Session("car-2", "B", vehicle_phases=3, weight=2.0),
    ],
    policy="laxity",
    now=1_772_470_000,
)
for r in result.sessions.values():
    print(r.id, r.current, r.phases, r.status, r.reason)
```

The site file used by the CLI has the same structure as JSON: `nodes`, `evses`,
`sessions`, optional `voltage`, `current_step` and a `simulation` block with `start`
and `end`. See [examples/parkade.json](examples/parkade.json).

| Object | Fields |
| --- | --- |
| Node | `id`, `parent`, `limit` (per-phase A, or one number for all three), `max_power_kw`, `max_imbalance` |
| EVSE | `id`, `node`, `max_current`, `min_current` (default 6), `rotation` (`"L2L3L1"`, or `"L3"` for single-phase) |
| Session | `id`, `evse`, `vehicle_phases`, `max_current`, `min_current`, `weight`, `priority`, `energy_needed_kwh`, `arrival`, `departure` |

## Testing

```bash
python -m unittest discover -s tests -v
```

Besides worked examples, the suite runs property tests over 800 random sites (random
trees, rotations, single- and three-phase vehicles, weights, priorities, power and
imbalance limits) and checks that every allocation is feasible, within each session's
bounds, integer when a step is set, and max-min fair: every session below its own
maximum has a saturated constraint on which no other session that rose above its floor
has a larger normalised share.

## Scope and limitations

- Setpoints are a snapshot. A real controller re-runs `allocate` when sessions start,
  stop or report new measurements; `simulate` shows what that loop does over a night.
- Vehicles are assumed to draw what they are offered. Vehicles that draw less (taper,
  full battery) should be passed with a lower `max_current` from measurements.
- Phase imbalance is handled conservatively, as described above.
- `phaseshare` computes setpoints; it does not talk to chargers. Feeding the results to
  OCPP `SetChargingProfile` is left to the integrating system.
- Electrical limits in the example files are illustrative. Use the ratings and code
  requirements of your installation.

## Licence

MIT. See [LICENSE](LICENSE).
