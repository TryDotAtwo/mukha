"""Exercise the coordinator with the small optical runtime fixture."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .lamina_ort import OrtCheckpoint
from .learning_gate import GRAPH_SHA256, MODEL_TICK_NS, MOVEMENT_ARMS, MOVEMENT_PLAN_SCHEMA
from .lesson_runtime import lesson_neural_checkpoint_sha256, physical_start_sha256, retained_probe_snapshot
from .optical_lesson import run_optical_lesson
from .pitch_bench import PitchBench
from .resident_ort_pilot import ResidentOrtSnapshot
from .resident_pilot import MOTOR_BODIES, ResidentPilot
from .test_optical_lesson import Circuit, Cockpit, Flight, ThermalInput, make_flight


class NativeCircuitFixture(Circuit):
    def checkpoint(self):
        value = np.array([self.m])
        route = OrtCheckpoint("fixture-route", self.tick, value, value[None, :], value)
        return ResidentOrtSnapshot("fixture-profile", "fixture-projector", self.tick, True,
                                   super().checkpoint(), route)

    def restore(self, state):
        super().restore(state.point)
        if state.ort.tick != self.tick or state.ort.release[0] != self.m:
            raise ValueError("unmatched test route checkpoint")


def make_native_flight(pitch, *, start=0):
    ids = np.arange(167216)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    projector = SimpleNamespace(project=lambda _: (np.empty(0, dtype=np.intp), np.empty(0)))
    pilot = ResidentPilot(NativeCircuitFixture(), ids, projector, thermal=ThermalInput())
    return Flight(PitchBench(pitch), Cockpit(), pilot, (0., 0.), neural_start_tick=start)


class OpticalLessonCoordinatorTest(unittest.TestCase):
    def test_donor_training_and_real_recall_or_stop_before_delay(self):
        self.check_coordinator(make_flight)

    def test_native_checkpoint_reaches_recall_at_unchanged_physical_start(self):
        self.check_coordinator(make_native_flight)
        snapshot = make_native_flight(.3).checkpoint()
        state = snapshot.pilot.circuit
        for changed, message in ((replace(state, projector_identity="other"), "configuration"),
                                 (replace(state, ort=replace(state.ort, tick=1)), "route clocks")):
            with self.assertRaisesRegex(ValueError, message):
                retained_probe_snapshot(snapshot, replace(snapshot, pilot=replace(snapshot.pilot, circuit=changed)))

    def check_coordinator(self, make):
        calls = []

        def factory(snapshot):
            flight = make(snapshot.plant["pitch_rad"], start=snapshot.neural_start_tick)
            advance = flight.advance
            step = flight.cockpit.step

            def moving_knee(*args, **kwargs):
                state = step(*args, **kwargs)
                flight.cockpit.state = replace(flight.cockpit.state,
                                               right_knee_opening_rad=2.9 - .001 * (state.tick % 13))
                return flight.cockpit.observe()

            def observed_advance(*, temperature_c, induction, **kwargs):
                calls.append((flight.pilot.circuit.tick, temperature_c, induction))
                if flight.pilot.circuit.tick == 0 and not induction and temperature_c > 25.:
                    # The induction-off arm follows a different trajectory after the first heated step.
                    flight.plant.velocity = 0.
                return advance(temperature_c=temperature_c, induction=induction, **kwargs)

            flight.cockpit.step = moving_knee
            flight.advance = observed_advance
            return flight

        def prepare(directory, *, silent):
            first = make(.30)
            second = make(.05)
            # The fixture uses the actual bench update and deliberately
            # assigns different initial velocities as test inputs.
            first.plant.velocity = 0. if silent else -36.
            second.plant.velocity = 20.
            starts = {"a": (first.checkpoint(), make(.29).checkpoint()),
                      "b": (second.checkpoint(), make(-.29).checkpoint())}
            cases = [
                {"id": key, "yoke_from": donor, "target_rad": 0., "training_ticks": 150, "probe_ticks": 50,
                 "knee_match_tick_range": [0, 100], "training_start_sha256": physical_start_sha256(starts[key][0]),
                 "probe_start_sha256": physical_start_sha256(starts[key][1]),
                 "parent_sha256": lesson_neural_checkpoint_sha256(starts[key][0].pilot)}
                for key, donor in (("a", "b"), ("b", "a"))
            ]
            plan = {
                "schema": MOVEMENT_PLAN_SCHEMA, "graph_sha256": GRAPH_SHA256, "plant_sha256": "1" * 64,
                "runtime_sha256": "2" * 64, "thermal_bridge_sha256": "3" * 64, "tick_ns": MODEL_TICK_NS,
                "ambient_c": 25., "temperature_tolerance_c": .1, "heat_error_rad": .2,
                "min_improvement_rad": .01, "knee_match_atol_rad": .005, "pairs": cases,
            }
            path = directory / "plan.json"
            raw = json.dumps(plan).encode()
            path.write_bytes(raw)
            return {"plan_path": path, "plan_sha256": hashlib.sha256(raw).hexdigest(), "starts": starts,
                    "make_flight": factory, "heat_phase": lambda _tick, _step, on: 29. if on else 25.}

        short_delay_ns = 50 * MODEL_TICK_NS
        with (tempfile.TemporaryDirectory() as temp,
              patch("simplified_flight.optical_lesson.DELAY_NS", short_delay_ns),
              patch("simplified_flight.lesson_runtime.DELAY_NS", short_delay_ns),
              patch("simplified_flight.learning_gate.DELAY_NS", short_delay_ns)):
            directory = Path(temp)
            blocked_output = directory / "blocked"
            blocked = run_optical_lesson(**prepare(directory, silent=True), output_dir=blocked_output)
            self.assertEqual((blocked["status"], blocked["pair_id"], blocked["arm"]),
                             ("training_controls_blocked", "a", "contingent"))
            self.assertEqual(blocked["delay_ticks_advanced"], 0)
            self.assertEqual(calls, [(tick, 29., True) for tick in (0, 50, 100)])
            self.assertFalse(blocked_output.exists())

            calls.clear()
            result = run_optical_lesson(**prepare(directory, silent=False), output_dir=directory / "records")
            # Physically distinguishable control inputs admit scoring. This
            # fixture deliberately has no learned improvement.
            self.assertEqual(result["status"], "recorded_controls_failed")
            rows = {}
            for path in result["record_paths"]:
                record = json.loads(Path(path).read_bytes())
                rows[record["pair_id"], record["arm"]] = record["stages"]
            self.assertEqual(set(rows), {(case, arm) for case in ("a", "b") for arm in MOVEMENT_ARMS})
            for case, donor in (("a", "b"), ("b", "a")):
                a = rows[case, "yoked"]["training"]["samples"]
                b = rows[donor, "contingent"]["training"]["samples"]
                self.assertEqual([sample[2:4] for sample in a], [sample[2:4] for sample in b])
                paired = rows[case, "contingent"]["training"]["samples"]
                off = rows[case, "induction_off"]["training"]["samples"]
                self.assertEqual([sample[2:4] for sample in off], [sample[2:4] for sample in paired])
            self.assertTrue(any(abs(tilt) > .2 and not heat for _, tilt, heat, *_ in
                                rows["a", "induction_off"]["training"]["samples"]))
            for (case, arm), stages in rows.items():
                self.assertEqual(stages["delay"]["samples"][0][0], 150)
                self.assertEqual(stages["after"]["samples"][0][0], 200)
                self.assertEqual(stages["delay"]["neural_after_sha256"], stages["after"]["neural_before_sha256"])
                self.assertEqual(stages["before"]["start_sha256"], stages["after"]["start_sha256"])
                self.assertTrue(all(sample[4] == (arm != "induction_off") for sample in stages["training"]["samples"]))
            self.assertEqual(calls.count((150, 25., False)), 8)
            self.assertEqual(calls.count((200, 25., False)), 8)
