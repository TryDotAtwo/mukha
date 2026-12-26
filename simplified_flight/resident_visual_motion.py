"""Experimental right-eye VS input to one DN in the resident point solver."""

from dataclasses import dataclass
import math

import numpy as np

from .dnovs2_working_point import BASELINE_PERIODS, DT_MS, REFRACTORY_TICKS, TAU_MS
from .resident_pilot import PilotSnapshot, ResidentPilot, compact_indices
from .streaming_vs import StreamingVS, VSState


DNOVS2_RIGHT = 11872
TICKS_PER_MS = round(1.0 / DT_MS)


@dataclass(frozen=True, slots=True)
class VisualMotionSnapshot(PilotSnapshot):
    visual_motion: VSState | None = None
    coupling_enabled: bool | None = None


class DNOVS2Coupling:
    """A conditional working point. Ordinary synaptic increments stay native.

    On an eligible tick the native threshold has already read prepared voltage.
    Store the coupled passive part divided by native leak so that the next
    prepare sees it after one multiplication by that leak. Ordinary synaptic
    current is still added by the native prepare, with the original coefficient.
    """

    def __init__(self, reference, index, *, enabled):
        if (not isinstance(enabled, bool) or float(reference.dt) != DT_MS
                or float(reference.a) != math.exp(-DT_MS / TAU_MS)
                or float(reference.rest) != -52.0 or float(reference.reset) != -52.0
                or float(reference.threshold) != -45.0 or reference.refractory != REFRACTORY_TICKS
                or not reference.ordinary[index] or reference.sensory[index]):
            raise ValueError("DNOVS2 working point requires the pinned ordinary CPU membrane profile")
        self.index = index
        self.enabled = enabled
        self.leak = float(reference.a)
        self.rest = float(reference.rest)
        # Reuse the 30 Hz, k=0.5 condition of the held-angle diagnostic even
        # when the visual term is cut, so the sham retains the same tonic/shunt.
        self.transfer = 0.5
        self.q = math.exp(-DT_MS / (TAU_MS * (1.0 - self.transfer)))
        _, period, _ = BASELINE_PERIODS
        steps = period - REFRACTORY_TICKS - 0.5
        equilibrium = 7.0 / -math.expm1(math.log(self.q) * steps)
        self.tonic = (1.0 - self.q) * equilibrium
        self._start = -1
        self._end = -1
        self._input = np.empty(0)

    def stage(self, start, previous, samples):
        held = np.concatenate(([previous], samples[:-1]))
        self._stage(start, len(samples) * TICKS_PER_MS, held)

    def stage_tick(self, tick, previous):
        self._stage(tick, 1, np.asarray([previous]))

    def _stage(self, start, ticks, held):
        self._start = start
        self._end = start + ticks
        self._input = held * ((1.0 - self.q) * self.transfer if self.enabled else 0.0)

    def motion_at(self, tick):
        if not self._start <= tick < self._end:
            raise RuntimeError("DNOVS2 voltage applied outside its staged eye interval")
        return self._input[(tick - self._start) // TICKS_PER_MS]

    def __call__(self, tick, voltage, eligible):
        motion = self.motion_at(tick)
        if eligible[self.index]:
            prior = voltage[self.index] - self.rest
            voltage[self.index] = self.rest + (self.q * prior + self.tonic + motion) / self.leak


class ResidentVisualMotionPilot(ResidentPilot):
    """Route held eye frames through VS, one native DN and the full graph."""

    def __init__(self, circuit, body_ids, projector, detector, *, coupling_enabled, monitor_bodies=(), thermal=None,
                 right_knee=None, left_throttle=False):
        if not isinstance(detector, StreamingVS):
            raise TypeError("visual motion requires the resident right-eye VS filter")
        if circuit._point_callback is not None:
            raise ValueError("visual-motion coupling would overwrite an existing circuit owner")
        self.detector = detector
        index, = compact_indices(body_ids, (DNOVS2_RIGHT,))
        self.coupling = DNOVS2Coupling(circuit.reference, index, enabled=coupling_enabled)
        self.last_vs = None
        super().__init__(circuit, body_ids, projector, thermal=thermal, right_knee=right_knee,
                         monitor_bodies=(DNOVS2_RIGHT, *monitor_bodies), left_throttle=left_throttle)

    def _check_interval(self, tick, eyes, temperature_c, induction):
        if (type(tick) is not int or tick < 0 or tick != self.circuit.tick
                or self.detector.time_ms != tick // TICKS_PER_MS or type(induction) is not bool
                or not math.isfinite(temperature_c) or eyes.tick > tick):
            raise ValueError("visual motion requires an aligned eye interval and finite temperature")
        if self.thermal is None and (induction or temperature_c != 25.0):
            raise ValueError("the acute visual-motion probe requires an aligned eye interval at 25 C")
        if self.circuit._point_callback is not None:
            raise RuntimeError("visual-motion coupling does not own the native callback")

    def advance(self, tick, observation, *, induction):
        eyes = observation.eyes
        self._check_interval(tick, eyes, observation.temperature_c, induction)
        self.coupling.stage_tick(tick, self.detector.voltage_mv)
        self.circuit._point_callback = self.coupling
        try:
            command = super().advance(tick, observation, induction=induction)
        finally:
            self.circuit._point_callback = None
        # The native cell uses the last completed VS sample. At the end of
        # this exposure millisecond commit the next sample for the next tick.
        self.last_vs = None
        if (tick + 1) % TICKS_PER_MS == 0:
            self.last_vs = self.detector.advance(tick // TICKS_PER_MS, eyes.right_rgb)
        return command

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        self._check_interval(tick, eyes, temperature_c, induction)
        if (self.requires_tick_observation or type(ticks) is not int or not TICKS_PER_MS <= ticks <= 4096
                or tick % TICKS_PER_MS or ticks % TICKS_PER_MS):
            raise ValueError("held visual motion requires a whole optical interval and no per-tick inputs")
        previous = self.detector.voltage_mv
        samples = self.detector.advance(tick // TICKS_PER_MS, eyes.right_rgb, ticks // TICKS_PER_MS)
        self.coupling.stage(tick, previous, samples)
        self.circuit._point_callback = self.coupling
        try:
            commands = super().advance_held(tick, eyes, temperature_c, ticks, induction=induction)
        finally:
            self.circuit._point_callback = None
        self.last_vs = samples
        return commands

    def checkpoint(self):
        state = super().checkpoint()
        if state.tick // TICKS_PER_MS != self.detector.time_ms:
            raise RuntimeError("visual detector and circuit clocks disagree")
        return VisualMotionSnapshot(tick=state.tick, circuit=state.circuit, activation=state.activation,
                                    thermal=state.thermal, left_extensor_activation=state.left_extensor_activation,
                                    right_knee=state.right_knee, visual_motion=self.detector.checkpoint(),
                                    coupling_enabled=self.coupling.enabled)

    def restore(self, state):
        if (not isinstance(state, VisualMotionSnapshot) or not isinstance(state.visual_motion, VSState)
                or state.coupling_enabled is not self.coupling.enabled
                or type(state.tick) is not int or state.tick < 0
                or state.tick // TICKS_PER_MS != state.visual_motion.time_ms
                or state.right_knee != self._right_knee
                or (state.thermal is None) != (self.thermal is None)):
            raise ValueError("incompatible DNOVS2 coupling state")
        self.detector.restore(state.visual_motion)
        super().restore(state)
        self.last_vs = None
