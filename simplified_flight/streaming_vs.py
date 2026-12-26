"""Causal frame-by-frame form of the frozen right-eye projected VS model."""

from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from .flight_vision import _EyeSampler
from .vs_population_check import FIXED_RATIO, SHAPE, V_EXC, V_INH


@dataclass(frozen=True, slots=True)
class VSState:
    identity: str
    time_ms: int
    fast: bytes
    slow: bytes
    lpi: bytes
    excitation: float
    inhibition: float
    voltage_mv: float


class StreamingVS:
    """Consume actual right-eye images in integer-ms steps and report ΔV of VS 10112.

    The 1 ms sample phase is part of the frozen detector. At each step the
    previous sample enters the motion calculation, even across frame changes.
    """

    BODY_ID = 10112
    TAU_MS = 50.

    def __init__(self, rays, population):
        pairs, scatter, direction, excitation, convergence, lpi, _ = population
        rays = np.asarray(rays, dtype=np.float64)
        self._sample = _EyeSampler(rays, SHAPE)
        self._n = len(rays)
        self._motion = scatter.copy()
        self._convergence = convergence.copy()
        self._direction, self._excitation, self._lpi = (
            np.array(x, dtype=np.float64, copy=True) for x in (direction, excitation, lpi)
        )
        on, lower, upper = pairs.T
        self._lower, self._upper = lower + on * self._n, upper + on * self._n
        digest = sha256(b'mukha.projected-vs.1ms.50ms.ratio8.v1')
        for x in (rays, pairs, self._direction, self._excitation, self._lpi,
                  self._motion.indptr, self._motion.indices, self._motion.data,
                  self._convergence.indptr, self._convergence.indices, self._convergence.data):
            digest.update(str((x.shape, x.dtype.str)).encode('ascii'))
            digest.update(x.tobytes())
        self.identity = digest.hexdigest()
        self._a50, self._a10, self._a4 = (math.exp(-1. / tau) for tau in (self.TAU_MS, 10., 4.))
        self._fast = np.zeros(2 * self._n)
        self._slow = np.zeros_like(self._fast)
        self._lpi_state = np.zeros_like(self._lpi)
        self._exc_state = self._inh_state = self.voltage_mv = 0.
        self.time_ms = 0

    def advance(self, start_ms, right_rgb, hold_ms=1, *, observe_motion=None):
        """Advance over the supplied exposure and return one voltage per ms."""
        if type(start_ms) is not int or start_ms != self.time_ms or type(hold_ms) is not int or hold_ms < 1:
            raise ValueError("projected VS requires a continuous integer-ms clock")
        rgb = np.asarray(right_rgb)
        if (rgb.shape != SHAPE or rgb.dtype.kind != "f" or not np.isfinite(rgb).all() or
                np.any(rgb < 0.) or np.any(rgb > 1.)):
            raise ValueError("expected a finite linear right-eye RGB image")
        signed = 1. - 2. * self._sample.sample(rgb)
        return self._advance_samples(signed, hold_ms, observe_motion=observe_motion)

    def _advance_samples(self, signed, hold_ms, *, observe_motion=None):
        current = np.concatenate((np.maximum(-signed, 0.), np.maximum(signed, 0.)))
        lo, hi = self._lower, self._upper
        voltage = np.empty(hold_ms)
        for t in range(hold_ms):
            fast = self._fast
            slow = (1. - self._a50) * fast + self._a50 * self._slow
            product = slow[lo] * fast[hi] - slow[hi] * fast[lo]
            activity = np.maximum((self._motion @ product) * self._direction, 0.)
            lpi_state = (1. - self._a10) * (self._convergence @ activity) + self._a10 * self._lpi_state
            e = (1. - self._a4) * (activity @ self._excitation) + self._a4 * self._exc_state
            i = (1. - self._a4) * (lpi_state @ self._lpi) + self._a4 * self._inh_state
            total = 1. + e + FIXED_RATIO * i
            target = (V_EXC * e + V_INH * FIXED_RATIO * i) / total
            self.voltage_mv = target + (self.voltage_mv - target) * np.exp(-total / 20.)
            self._fast, self._slow, self._lpi_state = current, slow, lpi_state
            self._exc_state, self._inh_state = e, i
            voltage[t] = self.voltage_mv
            if observe_motion is not None:
                activity.setflags(write=False)
                observe_motion(activity)
        self.time_ms += hold_ms
        return voltage

    def checkpoint(self):
        return VSState(self.identity, self.time_ms, self._fast.tobytes(), self._slow.tobytes(),
                       self._lpi_state.tobytes(), float(self._exc_state), float(self._inh_state),
                       float(self.voltage_mv))

    def restore(self, state):
        if (not isinstance(state, VSState) or state.identity != self.identity or
                type(state.time_ms) is not int or state.time_ms < 0 or
                not all(math.isfinite(x) for x in (state.excitation, state.inhibition, state.voltage_mv)) or
                state.excitation < 0. or state.inhibition < 0.):
            raise ValueError("incompatible projected VS state")
        buffers = (state.fast, state.slow, state.lpi)
        shapes = (2 * self._n, 2 * self._n, len(self._lpi))
        if any(type(buf) is not bytes or len(buf) != width * 8 for buf, width in zip(buffers, shapes)):
            raise ValueError("invalid projected VS state buffer")
        arrays = tuple(np.frombuffer(buf, dtype=np.float64) for buf in buffers)
        if any(not np.all(np.isfinite(x) & (x >= 0.)) for x in arrays):
            raise ValueError("nonfinite or negative projected VS state")
        self._fast, self._slow, self._lpi_state = arrays
        self._exc_state, self._inh_state, self.voltage_mv = state.excitation, state.inhibition, state.voltage_mv
        self.time_ms = state.time_ms
