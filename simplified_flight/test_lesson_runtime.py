"""Check the lesson boundary with a two-tick stand-in for the embodied runtime."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
import unittest

import numpy as np

from .lesson_runtime import physical_start_sha256, run_stage


@dataclass(frozen=True)
class BodySnapshot:
    tick: int
    integration_f64_le: bytes
    right_knee_opening_rad: float = 2.9


@dataclass(frozen=True)
class Eyes:
    tick: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class Flight:
    neural_ticks = 2

    def __init__(self, absolute_tick, *, pose=b"neutral", activation=(0.1, 0.2),
                 thermal=(25.0,), eye_level=0.5, altimeter_start_s=0.):
        self.neural_start_tick = absolute_tick
        self.circuit = SimpleNamespace(tick=absolute_tick, checkpoint=self.neural_checkpoint)
        self.neural_checkpoints = 0
        self.applied_phases = []
        self.pilot = SimpleNamespace(circuit=self.circuit)
        self.body = BodySnapshot(0, pose)
        self.cockpit = SimpleNamespace(observe=lambda: self.body)
        self.plant = SimpleNamespace(tick=0, pitch_rad=0.2, state=lambda: self.plant)
        frame = np.full((1, 2, 3), eye_level, dtype=np.float32)
        self.eyes = Eyes(0, frame, frame.copy())
        self.activation, self.thermal = activation, thermal
        self.altimeter_start_s = altimeter_start_s

    def neural_checkpoint(self):
        self.neural_checkpoints += 1
        return {"tick": self.circuit.tick, "m": np.array([self.neural_start_tick / 100])}

    def checkpoint(self):
        pilot = SimpleNamespace(tick=self.circuit.tick, circuit=self.circuit.checkpoint(),
                                activation=self.activation, left_extensor_activation=0.1,
                                thermal=self.thermal)
        return SimpleNamespace(target_xy=(0.0, 0.0), plant={"tick": self.plant.tick, "pitch_rad": 0.2},
                               body=self.body, pilot=pilot, eyes=self.eyes,
                               effective_gravity_mm_s2=(0.0, 0.0, -1625.0),
                               neural_start_tick=self.neural_start_tick, side_attitude_panel=True,
                               spectral_spot=None, altimeter_start_s=self.altimeter_start_s)

    def advance(self, *, induction, temperature_c, capture, observe_body_step):
        self.applied_phases.append((induction, temperature_c))
        for _ in range(self.neural_ticks):
            self.body = replace(self.body, tick=self.body.tick + 1,
                                right_knee_opening_rad=self.body.right_knee_opening_rad - 0.01)
            observe_body_step(self.body)
            self.circuit.tick += 1
        self.plant.tick += 1
        return self.plant, self.body


class LessonRuntimeTest(unittest.TestCase):
    def test_movement_only_observes_kinematics_with_induction_and_without_heat(self):
        flight = Flight(50)
        options = dict(stage="training", arm="movement_only", ticks=4,
                       start_sha256=physical_start_sha256(flight.checkpoint()), temperature_tolerance_c=0.1)
        phases = []

        def thermal(tick, length, heater):
            phases.append((tick, length, heater))
            return 25.0

        record = run_stage(flight, heat_phase=thermal, **options)
        self.assertEqual(phases, [(50, 2, False), (52, 2, False)])
        self.assertEqual(flight.applied_phases, [(True, 25.0), (True, 25.0)])
        for offset, sample in enumerate(record["samples"]):
            self.assertEqual(sample[:5], [50 + offset, 0.2, False, 25.0, True])
            self.assertAlmostEqual(sample[5], 2.9 - offset * 0.01)

        warm = Flight(50)
        with self.assertRaisesRegex(ValueError, "outside the declared ambient range"):
            run_stage(warm, heat_phase=lambda *_: 26.0, **options)
        self.assertEqual(warm.applied_phases, [])

    def test_matched_physical_start_uses_live_state_before_heat_or_motion(self):
        planned = physical_start_sha256(Flight(0).checkpoint())
        common = dict(arm="contingent", ticks=2, start_sha256=planned, temperature_tolerance_c=0.1)
        baseline = run_stage(Flight(0), stage="before", heat_phase=lambda *_: 25.0, **common)
        rebuilt = Flight(100)
        recall = run_stage(rebuilt, stage="after", heat_phase=lambda *_: 25.0, **common)
        self.assertEqual(recall["start_sha256"], baseline["start_sha256"])
        self.assertNotEqual(recall["neural_before_sha256"], baseline["neural_before_sha256"])
        self.assertEqual(recall["samples"], [[100, 0.2, False, 25.0, False],
                                             [101, 0.2, False, 25.0, False]])
        self.assertEqual(rebuilt.neural_checkpoints, 2)

        def reject_heat(*_):
            self.fail("an unmatched start invoked the heat phase")

        for change in ({"pose": b"shifted"}, {"activation": (0.3, 0.2)},
                       {"thermal": (25.05,)}, {"eye_level": 0.45}, {"altimeter_start_s": 2.}):
            with self.subTest(change=change):
                mismatch = Flight(100, **change)
                with self.assertRaisesRegex(ValueError, "physical and peripheral lesson start"):
                    run_stage(mismatch, stage="after", heat_phase=reject_heat, **common)
                self.assertEqual((mismatch.circuit.tick, mismatch.plant.tick, mismatch.body.tick),
                                 (100, 0, 0))
                self.assertEqual(mismatch.neural_checkpoints, 1)
