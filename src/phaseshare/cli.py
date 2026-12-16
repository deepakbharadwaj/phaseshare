"""Command line interface: `phaseshare allocate | simulate | rotations <site.json>`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import List, Optional, Sequence

from .allocate import POLICIES, allocate
from .model import PHASES, Session, Site, parse_time, session_from_dict, site_from_dict
from .rotation import apply_rotations, suggest_rotations
from .simulate import simulate


def _load(path: str, rotate: bool = False):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    site = site_from_dict(data)
    if rotate:
        site = apply_rotations(site, suggest_rotations(site).rotations)
    sessions = [session_from_dict(s) for s in data.get("sessions", [])]
    return data, site, sessions


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = []
    for n, r in enumerate(cells):
        lines.append("  ".join(c.rjust(w) if c[:1].isdigit() or c[:1] == "-" else c.ljust(w) for c, w in zip(r, widths)).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _bar(value: float, cap: float, width: int = 20) -> str:
    if cap <= 0:
        return ""
    filled = min(width, int(round(width * value / cap)))
    return "█" * filled + "·" * (width - filled)


def cmd_allocate(args: argparse.Namespace) -> int:
    _, site, sessions = _load(args.site, args.rotate)
    now = parse_time(args.at) if args.at else None
    result = allocate(site, sessions, policy=args.policy, now=now)
    if args.json:
        print(json.dumps({"sessions": {k: asdict(v) for k, v in result.sessions.items()},
                          "constraints": result.constraints,
                          "phase_load": result.phase_load}, indent=2))
        return 0
    rows = [
        (r.id, r.evse, f"{r.current:.1f}", "".join(r.phases), f"{r.power_kw:.2f}", r.status, r.reason)
        for r in result.sessions.values()
    ]
    print(_table(("session", "evse", "A", "phases", "kW", "status", "limited by"), rows))
    print()
    load_rows = []
    for node_id, node in site.nodes.items():
        loads = result.phase_load[node_id]
        for p, v in zip(PHASES, loads):
            cap = node.limit[PHASES.index(p)] if node.limit else None
            load_rows.append((node_id, p, f"{v:.1f}", "-" if cap is None else f"{cap:.1f}", _bar(v, cap) if cap else ""))
    print(_table(("node", "phase", "load A", "limit A", ""), load_rows))
    print(f"\ntotal {result.total_power_kw():.2f} kW across {sum(1 for r in result.sessions.values() if r.current > 0)} charging session(s)")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    data, site, sessions = _load(args.site, args.rotate)
    sim = data.get("simulation", {})
    start = parse_time(args.start or sim.get("start"))
    end = parse_time(args.end or sim.get("end"))
    if start is None or end is None:
        print("error: simulation needs --start and --end (or a 'simulation' block in the file)", file=sys.stderr)
        return 2
    policies: List[str] = list(POLICIES) if args.compare else [args.policy]
    rows = []
    results = []
    for policy in policies:
        r = simulate(site, sessions, start, end, step_seconds=args.step, policy=policy)
        results.append(r)
        worst_peak = max(max(v) for v in r.peak_phase_load.values())
        rows.append(
            (
                policy,
                f"{r.delivered_kwh:.1f}",
                f"{r.unmet_kwh:.1f}",
                f"{r.fully_charged}/{len(r.outcomes)}",
                f"{r.jain_index:.3f}",
                f"{worst_peak:.1f}",
            )
        )
    print(_table(("policy", "delivered kWh", "unmet kWh", "fully charged", "Jain fairness", "peak phase A"), rows))
    if not args.compare:
        r = results[0]
        print()
        out_rows = []
        for o in r.outcomes.values():
            finished = "-" if o.finished_at is None else f"+{(o.finished_at - start) / 3600:.2f} h"
            out_rows.append((o.id, f"{o.requested_kwh:.1f}", f"{o.delivered_kwh:.1f}", f"{100 * o.satisfaction:.0f}%", finished, f"{o.deferred_seconds / 60:.0f} min"))
        print(_table(("session", "requested kWh", "delivered kWh", "met", "finished", "waited at 0 A"), out_rows))
    return 0


def cmd_rotations(args: argparse.Namespace) -> int:
    _, site, _ = _load(args.site)
    advice = suggest_rotations(site)
    changes = advice.changes(site)
    if changes:
        rows = [(k, "".join(a), "".join(b)) for k, (a, b) in sorted(changes.items())]
        print(_table(("evse", "current wiring", "suggested wiring"), rows))
    else:
        print("Current wiring is already balanced.")
    print()
    rows = [(n, f"{b:.0f}", f"{a:.0f}") for n, (b, a) in advice.worst_case.items()]
    print(_table(("node", "worst phase A before", "after"), rows))
    print("\nWorst case: every vehicle single-phase at full EVSE current.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phaseshare", description="Three-phase-aware fair-share current allocation for EV charging sites.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("allocate", help="compute setpoints for the sessions in the file")
    p.add_argument("site")
    p.add_argument("--policy", choices=POLICIES, default="priority")
    p.add_argument("--at", help="current time (ISO 8601), used by the laxity policy")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--rotate", action="store_true", help="apply the suggested phase rotations first")
    p.set_defaults(func=cmd_allocate)

    p = sub.add_parser("simulate", help="simulate a charging window")
    p.add_argument("site")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--step", type=float, default=300.0, help="seconds between reallocations (default 300)")
    p.add_argument("--policy", choices=POLICIES, default="laxity")
    p.add_argument("--compare", action="store_true", help="run every policy and compare")
    p.add_argument("--rotate", action="store_true", help="apply the suggested phase rotations first")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("rotations", help="suggest phase rotations for three-phase EVSEs")
    p.add_argument("site")
    p.set_defaults(func=cmd_rotations)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
