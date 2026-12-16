import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout

from phaseshare import (
    Constraint,
    Evse,
    Item,
    ModelError,
    Node,
    Session,
    Site,
    allocate,
    apply_rotations,
    build_constraints,
    parse_phases,
    progressive_fill,
    simulate,
    suggest_rotations,
    violations,
)
from phaseshare.cli import main

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "parkade.json")


def site(nodes, evses, step=None, voltage=230.0):
    return Site(nodes={n.id: n for n in nodes}, evses={e.id: e for e in evses}, voltage=voltage, current_step=step)


class ProgressiveFillTests(unittest.TestCase):
    def test_equal_split(self):
        c = Constraint("bus", 30.0, {"a": 1.0, "b": 1.0, "c": 1.0})
        r = progressive_fill([Item(k, 1.0, 0.0, 100.0) for k in "abc"], [c])
        for k in "abc":
            self.assertAlmostEqual(r.allocation[k], 10.0)
            self.assertEqual(r.bottleneck[k], "bus")

    def test_weights_and_ceilings_redistribute(self):
        c = Constraint("bus", 40.0, {"a": 1.0, "b": 1.0, "c": 1.0})
        r = progressive_fill([Item("a", 2.0, 0, 100), Item("b", 1.0, 0, 100), Item("c", 1.0, 0, 4)], [c])
        self.assertAlmostEqual(r.allocation["c"], 4.0)
        self.assertEqual(r.bottleneck["c"], "max")
        self.assertAlmostEqual(r.allocation["a"], 24.0)
        self.assertAlmostEqual(r.allocation["b"], 12.0)

    def test_floors_hold_until_the_level_catches_up(self):
        c = Constraint("bus", 30.0, {"a": 1.0, "b": 1.0})
        r = progressive_fill([Item("a", 1.0, 20.0, 32.0), Item("b", 1.0, 6.0, 32.0)], [c])
        self.assertAlmostEqual(r.allocation["a"], 20.0)
        self.assertAlmostEqual(r.allocation["b"], 10.0)

    def test_nested_bottlenecks(self):
        # a and b share a 10 A circuit, everyone shares a 40 A feeder.
        cs = [Constraint("circuit", 10.0, {"a": 1.0, "b": 1.0}), Constraint("feeder", 40.0, {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})]
        r = progressive_fill([Item(k, 1.0, 0, 100) for k in "abcd"], cs)
        self.assertAlmostEqual(r.allocation["a"], 5.0)
        self.assertAlmostEqual(r.allocation["c"], 15.0)
        self.assertEqual(r.bottleneck["a"], "circuit")
        self.assertEqual(r.bottleneck["c"], "feeder")


class AllocationTests(unittest.TestCase):
    def test_single_phase_car_competes_only_on_its_phase(self):
        s = site(
            [Node("panel", limit=(32, 32, 32))],
            [Evse("e1", "panel", 32, rotation=parse_phases("L1L2L3")), Evse("e2", "panel", 32, rotation=parse_phases("L1L2L3"))],
        )
        sessions = [Session("three", "e1", vehicle_phases=3), Session("single", "e2", vehicle_phases=1)]
        r = allocate(s, sessions)
        self.assertAlmostEqual(r.current("three"), 16.0)
        self.assertAlmostEqual(r.current("single"), 16.0)
        self.assertEqual(r.sessions["single"].phases, ("L1",))
        rotated = apply_rotations(s, {"e2": parse_phases("L2L3L1")})
        r2 = allocate(rotated, sessions)
        # Rotation moves the single-phase car onto L2; L2 still carries the three-phase car.
        self.assertAlmostEqual(r2.current("three"), 16.0)
        self.assertAlmostEqual(r2.current("single"), 16.0)
        self.assertEqual(r2.sessions["single"].phases, ("L2",))
        rotated3 = apply_rotations(s, {"e1": parse_phases("L1"), "e2": parse_phases("L2")})
        r3 = allocate(rotated3, sessions)
        self.assertAlmostEqual(r3.current("three"), 32.0)
        self.assertAlmostEqual(r3.current("single"), 32.0)

    def test_minimum_current_defers_rather_than_undercharges(self):
        s = site([Node("panel", limit=(10, 10, 10))], [Evse("e1", "panel", 32), Evse("e2", "panel", 32)])
        r = allocate(s, [Session("a", "e1"), Session("b", "e2", priority=1)])
        self.assertEqual(r.sessions["b"].status, "charging")
        self.assertAlmostEqual(r.current("b"), 10.0)
        self.assertEqual(r.sessions["a"].status, "deferred")
        self.assertEqual(r.current("a"), 0.0)
        self.assertIn("panel/L1", r.sessions["a"].reason)

    def test_round_robin_rotates_the_deferred_session(self):
        s = site([Node("panel", limit=(10, 10, 10))], [Evse("e1", "panel", 32), Evse("e2", "panel", 32)])
        sessions = [Session("a", "e1"), Session("b", "e2")]
        first = allocate(s, sessions, policy="round-robin", last_served={})
        winner = next(k for k, v in first.sessions.items() if v.current > 0)
        second = allocate(s, sessions, policy="round-robin", last_served={winner: 100.0})
        self.assertEqual(second.current(winner), 0.0)

    def test_laxity_admits_the_session_that_would_otherwise_miss_its_departure(self):
        s = site([Node("panel", limit=(10, 10, 10))], [Evse("e1", "panel", 32), Evse("e2", "panel", 32)])
        relaxed = Session("relaxed", "e1", energy_needed_kwh=5, departure=12 * 3600)
        urgent = Session("urgent", "e2", energy_needed_kwh=20, departure=2 * 3600)
        r = allocate(s, [relaxed, urgent], policy="laxity", now=0.0)
        self.assertGreater(r.current("urgent"), 0)
        self.assertEqual(r.current("relaxed"), 0.0)

    def test_power_limit(self):
        s = site([Node("site", max_power_kw=11.04)], [Evse("e1", "site", 32), Evse("e2", "site", 32)])
        r = allocate(s, [Session("a", "e1"), Session("b", "e2")])
        self.assertAlmostEqual(r.current("a"), 8.0)
        self.assertAlmostEqual(r.total_power_kw(), 11.04)

    def test_imbalance_limit(self):
        s = site([Node("panel", limit=(63, 63, 63), max_imbalance=10)], [Evse("e1", "panel", 32), Evse("e2", "panel", 32)])
        r = allocate(s, [Session("single", "e1", vehicle_phases=1), Session("three", "e2")])
        self.assertAlmostEqual(r.current("single"), 10.0)
        self.assertAlmostEqual(r.current("three"), 32.0)
        self.assertTrue(r.sessions["single"].reason.startswith("panel/imbalance"))

    def test_integer_steps_do_not_waste_capacity(self):
        s = site([Node("panel", limit=(32, 32, 32))], [Evse(f"e{i}", "panel", 32) for i in range(3)], step=1.0)
        r = allocate(s, [Session(f"s{i}", f"e{i}") for i in range(3)])
        currents = sorted(r.current(f"s{i}") for i in range(3))
        self.assertEqual(currents, [10.0, 11.0, 11.0])
        self.assertAlmostEqual(r.phase_load["panel"][0], 32.0)

    def test_vehicle_maximum_below_evse_minimum_is_deferred(self):
        s = site([Node("panel", limit=(32, 32, 32))], [Evse("e1", "panel", 32, min_current=6)])
        r = allocate(s, [Session("weird", "e1", max_current=4)])
        self.assertEqual(r.sessions["weird"].status, "deferred")


class PropertyTests(unittest.TestCase):
    def random_site(self, rnd: random.Random, imbalance: bool):
        nodes = [Node("root", limit=tuple(float(rnd.randint(20, 120)) for _ in range(3)), max_power_kw=rnd.choice([None, 30.0, 60.0]))]
        for i in range(rnd.randint(1, 4)):
            parent = rnd.choice([n.id for n in nodes])
            nodes.append(
                Node(
                    f"n{i}",
                    parent=parent,
                    limit=tuple(float(rnd.randint(10, 80)) for _ in range(3)),
                    max_imbalance=float(rnd.randint(8, 30)) if imbalance and rnd.random() < 0.5 else None,
                )
            )
        evses = []
        for i in range(rnd.randint(1, 10)):
            phases = rnd.choice(["L1L2L3", "L2L3L1", "L3L1L2", "L1", "L2", "L3"])
            evses.append(Evse(f"e{i}", rnd.choice([n.id for n in nodes]), float(rnd.choice([16, 32, 48])), rotation=parse_phases(phases)))
        sessions = [
            Session(
                f"s{i}",
                e.id,
                vehicle_phases=rnd.choice([1, 3]),
                weight=rnd.choice([1.0, 1.0, 2.0, 0.5]),
                priority=rnd.choice([0, 0, 1]),
                max_current=rnd.choice([None, 10.0, 16.0]),
            )
            for i, e in enumerate(evses)
            if rnd.random() < 0.85
        ]
        return nodes, evses, sessions

    def test_feasible_bounded_and_max_min_fair(self):
        for seed in range(400):
            rnd = random.Random(seed)
            nodes, evses, sessions = self.random_site(rnd, imbalance=False)
            s = site(nodes, evses, step=None)
            r = allocate(s, sessions)
            x = {k: v.current for k, v in r.sessions.items()}
            constraints = build_constraints(s, sessions)
            self.assertEqual(violations(x, constraints), [], f"seed {seed}")
            by_id = {ss.id: ss for ss in sessions}
            for k, res in r.sessions.items():
                lo, hi = s.bounds(by_id[k])
                if res.status == "deferred":
                    self.assertEqual(res.current, 0.0)
                    continue
                self.assertGreaterEqual(res.current, lo - 1e-6, f"seed {seed} {k}")
                self.assertLessEqual(res.current, hi + 1e-6, f"seed {seed} {k}")
                if res.current >= hi - 1e-6:
                    continue
                # Max-min fairness: some saturated constraint on k, where nobody that grew
                # above its floor has a higher normalised share than k.
                level_k = res.current / by_id[k].weight
                found = False
                for c in constraints:
                    if c.coefficients.get(k, 0) <= 0 or c.usage(x) < c.capacity - 1e-6:
                        continue
                    ok = True
                    for j in c.coefficients:
                        if j == k or r.sessions[j].status != "charging":
                            continue
                        lo_j, _ = s.bounds(by_id[j])
                        if x[j] > lo_j + 1e-6 and x[j] / by_id[j].weight > level_k + 1e-4:
                            ok = False
                            break
                    if ok:
                        found = True
                        break
                self.assertTrue(found, f"seed {seed}: session {k} has no bottleneck")

    def test_feasible_with_imbalance_limits_and_integer_steps(self):
        for seed in range(400):
            rnd = random.Random(10_000 + seed)
            nodes, evses, sessions = self.random_site(rnd, imbalance=True)
            s = site(nodes, evses, step=1.0)
            r = allocate(s, sessions, policy=rnd.choice(["priority", "fifo", "round-robin"]))
            x = {k: v.current for k, v in r.sessions.items()}
            self.assertEqual(violations(x, build_constraints(s, sessions)), [], f"seed {seed}")
            for v in r.sessions.values():
                self.assertEqual(v.current, round(v.current), f"seed {seed}: non-integer setpoint")


class SimulationTests(unittest.TestCase):
    def test_energy_is_integrated_and_capped_at_the_request(self):
        s = site([Node("panel", limit=(16, 16, 16))], [Evse("e1", "panel", 32)])
        r = simulate(s, [Session("a", "e1", energy_needed_kwh=5.52)], start=0, end=4 * 3600, step_seconds=300)
        o = r.outcomes["a"]
        self.assertAlmostEqual(o.delivered_kwh, 5.52)
        self.assertAlmostEqual(o.finished_at, 1800.0)  # 16 A x 230 V x 3 = 11.04 kW
        self.assertEqual(r.fully_charged, 1)

    def test_departure_ends_the_session(self):
        s = site([Node("panel", limit=(16, 16, 16))], [Evse("e1", "panel", 32)])
        r = simulate(s, [Session("a", "e1", energy_needed_kwh=100, departure=3600)], start=0, end=4 * 3600)
        self.assertAlmostEqual(r.outcomes["a"].delivered_kwh, 11.04)
        self.assertLess(r.outcomes["a"].satisfaction, 1.0)


class RotationTests(unittest.TestCase):
    def test_suggestion_spreads_conductor_one(self):
        s = site([Node("panel", limit=(64, 64, 64))], [Evse(f"e{i}", "panel", 32) for i in range(6)])
        advice = suggest_rotations(s)
        before, after = advice.worst_case["panel"]
        self.assertEqual(before, 192.0)
        self.assertEqual(after, 64.0)
        firsts = sorted(r[0] for r in advice.rotations.values())
        self.assertEqual(firsts, ["L1", "L1", "L2", "L2", "L3", "L3"])

    def test_single_phase_evses_are_fixed_and_balanced_around(self):
        s = site(
            [Node("panel")],
            [Evse("fixed", "panel", 32, rotation=("L1",)), Evse("a", "panel", 32), Evse("b", "panel", 32)],
        )
        advice = suggest_rotations(s)
        self.assertEqual(advice.rotations["fixed"], ("L1",))
        self.assertEqual(sorted(advice.rotations[k][0] for k in "ab"), ["L2", "L3"])


class ModelTests(unittest.TestCase):
    def test_rejects_bad_sites(self):
        with self.assertRaises(ModelError):
            site([Node("a", parent="b"), Node("b", parent="a")], [])
        with self.assertRaises(ModelError):
            site([Node("a", parent="missing")], [])
        with self.assertRaises(ModelError):
            parse_phases("L1L1")
        s = site([Node("a")], [Evse("e", "a", 32)])
        with self.assertRaises(ModelError):
            allocate(s, [Session("x", "e"), Session("y", "e")])


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def test_commands(self):
        code, out = self.run_cli("allocate", EXAMPLE)
        self.assertEqual(code, 0)
        self.assertIn("limited by", out)
        code, out = self.run_cli("allocate", EXAMPLE, "--json", "--rotate")
        self.assertEqual(code, 0)
        self.assertIn("sessions", json.loads(out))
        code, out = self.run_cli("rotations", EXAMPLE)
        self.assertIn("suggested wiring", out)
        code, out = self.run_cli("simulate", EXAMPLE, "--compare", "--step", "900")
        self.assertEqual(code, 0)
        self.assertIn("round-robin", out)

    def test_simulate_needs_a_window(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"nodes": [{"id": "a"}], "evses": [], "sessions": []}, fh)
        try:
            code, _ = self.run_cli("simulate", fh.name)
            self.assertEqual(code, 2)
        finally:
            os.unlink(fh.name)


if __name__ == "__main__":
    unittest.main()
