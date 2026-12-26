"""Exercise the optical lesson with instrumented circuit and cockpit fixtures."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from .embodied import EmbodiedFlight, EyeFrame
from .lesson_runtime import (
    MODEL_TICK_NS, lesson_neural_checkpoint_sha256, neural_checkpoint_sha256,
    physical_start_sha256, retained_probe_snapshot, run_stage,
)
from .pitch_bench import PitchBench
from .resident_pilot import MOTOR_BODIES, PilotSnapshot
from .resident_visual_motion import DNOVS2_RIGHT, ResidentVisualMotionPilot
from .streaming_vs import StreamingVS
from .test_lesson_runtime import BodySnapshot
from .vs_population_check import SHAPE


class Circuit:
    def __init__(self):
        self.reference = SimpleNamespace(dt=.1, a=math.exp(-.1 / 20.), rest=-52., reset=-52., threshold=-45.,
                                         refractory=22, ordinary=[True], sensory=[False])
        self._point_callback = None
        self.tick, self.m = 0, 0.
        self.trace = []

    def advance(self, tick, inputs, *, induction, observe_nodes):
        self.trace.append((tick, induction, float(inputs[:, -1].mean()), self._point_callback is not None))
        self.m += induction * inputs[0, -1]
        self.tick += len(inputs)
        return {"spikes": np.zeros((len(inputs), len(observe_nodes)), dtype=np.uint8)}

    def checkpoint(self):
        return {"mode": "combined_cpu_reference", "version": 1, "config_digest": "fixture",
                "point": {"tick": self.tick}, "m": float(self.m)}

    def restore(self, state):
        self.tick, self.m = state["point"]["tick"], state["m"]


class MotionCircuit(Circuit):
    """Read the actual staged callback once for each CNS tick."""

    def __init__(self):
        super().__init__()
        self.voltage = []

    def advance(self, tick, inputs, *, induction, observe_nodes):
        for t in range(tick, tick + len(inputs)):
            voltage = [-50.]
            if self._point_callback is not None:
                self._point_callback(t, voltage, [True])
            self.voltage.append(voltage[0])
        return super().advance(tick, inputs, induction=induction, observe_nodes=observe_nodes)


class ThermalInput:
    def project(self, tick, temperature_c, ticks):
        return [167215], np.array([temperature_c - 25.])

    def checkpoint(self):
        return ("stateless-fixture",)

    def restore(self, state):
        if state != self.checkpoint():
            raise ValueError("wrong test thermal interface")


class Cockpit:
    def __init__(self, pitch_contact_force_sensing=False):
        self.state = BodySnapshot(0, b"fixture")
        self.pitch_contact_force_sensing = pitch_contact_force_sensing

    def observe(self):
        eye = SimpleNamespace(position_mm=(0., 0., 0.))
        controls = SimpleNamespace(throttle=0., pitch=0., yaw=0., roll=0.)
        return SimpleNamespace(tick=self.state.tick, left_eye=eye, right_eye=eye, controls=controls,
                               left_knee_rad=0., right_knee_rad=0., neck_rad=(0., 0.),
                               right_knee_opening_rad=self.state.right_knee_opening_rad,
                               pitch_contact_normal_force_model_units=((0.01,), ()))

    def step(self, motors, *, effective_gravity_mm_s2):
        self.state = replace(self.state, tick=self.state.tick + 1)
        return self.observe()

    def snapshot(self):
        return self.state

    def restore(self, state):
        self.state = state


class Flight(EmbodiedFlight):
    def _render_eye_frame(self, craft, body):
        shade = np.linspace(.2, .8, SHAPE[0])
        if body.tick >= self.eye_ticks:
            shade = shade[::-1]
        image = np.broadcast_to(shade[:, None, None], SHAPE)
        return EyeFrame(body.tick, image, image)


def make_flight(pitch, *, start=0, thermal=True, pitch_contact_force_sensing=False, motion_trace=False,
                coupling_enabled=True):
    ids = np.arange(167216)
    ids[:1 + len(MOTOR_BODIES)] = [DNOVS2_RIGHT, *MOTOR_BODIES]
    ids[DNOVS2_RIGHT] = -1
    rays = np.array([[0., -27.], [0., 41.]])
    detector = StreamingVS(rays, (np.array([[0, 0, 1]]), csr_matrix([[1.]]), [1.], [1.],
                                  csr_matrix([[1.]]), [1.], None))
    projector = SimpleNamespace(project=lambda _: (np.empty(0, dtype=np.intp), np.empty(0)))
    circuit = MotionCircuit() if motion_trace else Circuit()
    pilot = ResidentVisualMotionPilot(circuit, ids, projector, detector, coupling_enabled=coupling_enabled,
                                      thermal=ThermalInput() if thermal else None)
    return Flight(PitchBench(pitch), Cockpit(pitch_contact_force_sensing), pilot, (0., 0.), neural_start_tick=start)


class OpticalLessonTest(unittest.TestCase):
    def test_pitch_contact_sensing_preserves_visual_voltage_and_resume(self):
        def new_flight(force, coupling=True):
            return make_flight(.2, pitch_contact_force_sensing=force, motion_trace=True, coupling_enabled=coupling)

        batched = new_flight(False)
        contact = new_flight(True)
        cut = new_flight(True, False)
        for flight in (batched, contact, cut):
            for _ in range(5):
                flight.advance()
        self.assertEqual(contact.pilot.circuit.voltage, batched.pilot.circuit.voltage)
        self.assertNotEqual(contact.pilot.circuit.voltage, cut.pilot.circuit.voltage)
        self.assertEqual(contact.pilot.checkpoint(), batched.pilot.checkpoint())

        restored = new_flight(True)
        restored.restore(contact.checkpoint())
        contact.pilot.circuit.voltage.clear()
        contact.advance()
        restored.advance()
        self.assertEqual(contact.pilot.circuit.voltage, restored.pilot.circuit.voltage)
        self.assertEqual(contact.pilot.checkpoint(), restored.pilot.checkpoint())

    def test_attached_heat_and_retained_visual_history_reach_the_same_lesson(self):
        common = dict(arm="contingent", ticks=50, temperature_tolerance_c=.1, heat_error_rad=.1)
        heater = lambda _tick, _ticks, on: 29. if on else 25.

        def stage(flight, name, expected_start=None):
            return run_stage(flight, stage=name, heat_phase=heater,
                             start_sha256=expected_start or physical_start_sha256(flight.checkpoint()), **common)

        initial = make_flight(.2)
        probe = initial.checkpoint()
        stage(initial, "before")
        trained = make_flight(.4)
        training = stage(trained, "training")
        with patch("simplified_flight.lesson_runtime.DELAY_NS", 50 * MODEL_TICK_NS):
            with self.assertRaisesRegex(ValueError, "ambient range in contingent/delay"):
                run_stage(trained, stage="delay", heat_phase=lambda *_: 29.,
                          start_sha256=physical_start_sha256(trained.checkpoint()), **common)
            self.assertEqual(trained.pilot.circuit.tick, 50)
            delay = stage(trained, "delay")
        self.assertEqual(trained.pilot.circuit.trace, [(0, 1, 4., True), (50, 0, 0., True)])
        self.assertEqual(training["neural_after_sha256"], delay["neural_before_sha256"])
        retained = trained.checkpoint()
        rebuilt = retained_probe_snapshot(probe, retained)
        self.assertNotEqual(rebuilt.pilot.visual_motion.fast, probe.pilot.visual_motion.fast)
        self.assertEqual(rebuilt.pilot.circuit["m"], 4.)
        self.assertEqual(physical_start_sha256(rebuilt), physical_start_sha256(probe))
        recalled = make_flight(.2, start=rebuilt.neural_start_tick)
        recalled.restore(rebuilt)
        recall = stage(recalled, "after", physical_start_sha256(probe))
        self.assertEqual(delay["neural_after_sha256"], recall["neural_before_sha256"])
        self.assertEqual(recalled.pilot.circuit.trace, [(100, 0, 0., True)])
        self.assertEqual(recall["samples"][0], [100, .2, False, 25., False])

        state = rebuilt.pilot
        changed = replace(state, visual_motion=replace(state.visual_motion, voltage_mv=state.visual_motion.voltage_mv + .1))
        self.assertNotEqual(lesson_neural_checkpoint_sha256(changed), recall["neural_before_sha256"])
        legacy = PilotSnapshot(state.tick, state.circuit, state.activation, state.thermal)
        self.assertEqual(lesson_neural_checkpoint_sha256(legacy), neural_checkpoint_sha256(state.circuit))
        with self.assertRaisesRegex(ValueError, "thermal checkpoint"):
            retained_probe_snapshot(probe, replace(retained, pilot=replace(retained.pilot, thermal=("other",))))
        with self.assertRaisesRegex(ValueError, "clocks"):
            retained_probe_snapshot(probe, replace(retained, neural_start_tick=1))

        acute = make_flight(.4, thermal=False)
        stage(acute, "before")
        with self.assertRaisesRegex(ValueError, "acute visual-motion probe"):
            stage(acute, "training")
        self.assertEqual((acute.pilot.circuit.tick, acute.pilot.detector.time_ms), (50, 5))
