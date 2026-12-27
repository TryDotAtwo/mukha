"""Exploratory R1–R6 to L1/L2 Ort conductance for the MaleCNS point runtime.

Only the caller-selected, anatomically pinned forward pairs belong to this
operator. The caller must remove their point-edge contribution exactly once.
All voltages are mV; times are ms; conductance is expressed as g/C per ms.
The per-contact scale, release curve and time constants are hypothesis inputs.
"""

from dataclasses import dataclass
import hashlib
import math
import operator
import struct

import numpy as np


@dataclass(frozen=True, slots=True)
class OrtCheckpoint:
    config_sha256: str
    tick: int
    release: np.ndarray
    history: np.ndarray
    conductance: np.ndarray


def _tick(value):
    value = operator.index(value)
    if not 0 <= value <= np.iinfo(np.int64).max:
        raise ValueError("Ort tick must be a nonnegative signed 64-bit integer")
    return value


def _integer_vector(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty integer vector")
    if np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} contains values outside the signed 64-bit range")
    return array.astype(np.int64, copy=False)


def _voltages(values, size, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape ({size},) and finite values")
    return array


def offset_groups(indices, offsets):
    """Group by identical discrete distributions without changing row identity."""
    if offsets is None:
        return ()
    if not isinstance(offsets,dict) or set(indices.tolist())!=set(offsets):
        raise ValueError("supply a voltage reference for every source and no other row")
    groups={}
    for k,row in enumerate(indices):
        vals=np.asarray(offsets[int(row)],np.float64)
        if vals.ndim!=1 or not len(vals) or not np.isfinite(vals).all():
            raise ValueError("invalid voltage reference")
        groups.setdefault(tuple(vals),[]).append(k)
    return tuple((np.asarray(ix,np.intp),np.asarray(a,np.float64)) for a,ix in groups.items())


def offset_moments(indices,offsets,rise):
    levels=np.empty(len(indices))
    slopes=np.empty(len(indices))
    for ix,dv in offset_groups(indices,offsets):
        q=.5+.5*np.tanh(.5*dv/rise)
        levels[ix]=q.mean()
        slopes[ix]=(4*q*(1-q)).mean()
    return levels,slopes


class LaminaOrt:
    """Step one causal graded-release, delayed-arrival and Ort filter per tick.

    At t, sample the ordinary point voltage before the integrator's reset.
    Set the source release x toward sigmoid((Vpre-midpoint)/rise) by an
    exact first-order step, then queue x until t + delay_ticks. Deliver the
    arriving x through the contact-count-weighted route, and step the target
    conductance g toward that arrival through a second first-order filter.
    For constant g for this tick, the exact chloride-only step at Vpost is
    (ECl - Vpost) * (1 - exp(-dt*g)). No presynaptic spike enters this law.

    The source, delay history and receptor start in equilibrium at the
    specified adapted source voltage, so a baseline sample produces no
    transient in g. The returned voltage step includes the tonic conductance.
    baseline_delta_mv() exposes its explicit voltage-dependent contribution
    for comparisons that use a matched-background convention.
    """

    def __init__(self, pre_indices, post_indices, contact_counts, *, dt_ms, delay_ticks,
                 release_tau_ms, rise_mv, release_midpoint_mv, chloride_mv,
                 max_rate_per_contact_ms, baseline_pre_mv, receptor_tau_ms, start_tick=0,
                 source_offsets_mv=None):
        pre = _integer_vector(pre_indices, "Ort source indices")
        post = _integer_vector(post_indices, "Ort target indices")
        counts = _integer_vector(contact_counts, "Ort contact counts")
        if pre.shape != post.shape or pre.shape != counts.shape:
            raise ValueError("Ort edge columns must have the same length")
        if np.any(pre < 0) or np.any(post < 0) or np.any(counts <= 0):
            raise ValueError("Ort edge indices must be nonnegative and their counts positive")
        order = np.lexsort((post, pre))
        pre, post, counts = pre[order], post[order], counts[order]
        if np.any((pre[1:] == pre[:-1]) & (post[1:] == post[:-1])):
            raise ValueError("duplicate Ort pair")

        dt, release_tau, rise, midpoint, chloride, rate, baseline, receptor_tau = map(
            float, (dt_ms, release_tau_ms, rise_mv, release_midpoint_mv, chloride_mv,
                    max_rate_per_contact_ms, baseline_pre_mv, receptor_tau_ms))
        parameters = (dt, release_tau, rise, midpoint, chloride, rate, baseline, receptor_tau)
        if not all(map(math.isfinite, parameters)) or min(dt, release_tau, rise, rate, receptor_tau) <= 0:
            raise ValueError("Ort requires finite parameters and positive times, rise and contact rate")
        self._delay = _tick(delay_ticks)
        self.tick = _tick(start_tick)
        self._dt, self._rise, self._midpoint, self._chloride = dt, rise, midpoint, chloride
        self._release_step = -math.expm1(-dt / release_tau)
        self._receptor_step = -math.expm1(-dt / receptor_tau)

        self.source_indices, self._source = np.unique(pre, return_inverse=True)
        self.target_indices, self._target = np.unique(post, return_inverse=True)
        self.source_indices.flags.writeable = False
        self.target_indices.flags.writeable = False
        self._rates = rate * counts
        self._max_conductance = np.bincount(
            self._target, self._rates, minlength=len(self.target_indices))
        if not np.isfinite(self._max_conductance).all():
            raise ValueError("Ort maximum aggregate conductance must be finite")

        self._groups = offset_groups(self.source_indices, source_offsets_mv)
        self._release = self._sigmoid(np.full(len(self.source_indices), baseline))
        self._history = np.repeat(self._release[None, :], self._delay + 1, axis=0)
        self._baseline_conductance = self._route(self._release)
        self._conductance = self._baseline_conductance.copy()

        digest = hashlib.sha256(b"male-cns-lamina-ort-v1\0")
        digest.update(struct.pack("<qq8d", len(pre), self._delay, *parameters))
        for column in (pre, post, counts):
            digest.update(column.astype("<i8", copy=False).tobytes())
        if self._groups:
            digest.update(b"distributed-voltage-offset-v1")
            for ix,dv in self._groups:
                ix.flags.writeable=dv.flags.writeable=False
                digest.update(struct.pack("<QQ",len(ix),len(dv)))
                digest.update(ix.astype("<i8",copy=False).tobytes())
                digest.update(dv.astype("<f8",copy=False).tobytes())
        self.config_sha256 = digest.hexdigest()

    def _sigmoid(self, voltage):
        if self._groups:
            # Voltage samples are a fixed distribution of offsets. Every
            # source keeps its own evolving voltage, history and targets.
            result=np.empty_like(voltage)
            for ix,dv in self._groups:
                z=voltage[ix,None]-self._midpoint+dv
                result[ix]=(.5+.5*np.tanh(.5*z/self._rise)).mean(axis=1)
            return result
        return .5 + .5 * np.tanh(.5 * (voltage - self._midpoint) / self._rise)

    def _route(self, release):
        return np.bincount(
            self._target, self._rates * release[self._source], minlength=len(self.target_indices))

    def _voltage_step(self, voltage, conductance):
        return (self._chloride - voltage) * -np.expm1(-self._dt * conductance)

    @property
    def conductance_rate_per_ms(self):
        return self._conductance.copy()

    @property
    def baseline_conductance_rate_per_ms(self):
        return self._baseline_conductance.copy()

    def baseline_delta_mv(self, post_mv):
        post = _voltages(post_mv, len(self.target_indices), "Ort target voltage")
        return self._voltage_step(post, self._baseline_conductance)

    def advance(self, tick, pre_mv, post_mv):
        """Update using compact vectors ordered as source_indices, target_indices."""
        post = _voltages(post_mv, len(self.target_indices), "Ort target voltage")
        self.advance_channels(tick, pre_mv)
        return self._voltage_step(post, self._conductance)

    def advance_channels(self, tick, pre_mv):
        """Advance the release and receptor state once, without applying a voltage."""
        tick = _tick(tick)
        if tick != self.tick:
            raise ValueError(f"Ort expected tick {self.tick}, received {tick}")
        next_tick = _tick(tick + 1)
        pre = _voltages(pre_mv, len(self.source_indices), "Ort source voltage")
        self._release += self._release_step * (self._sigmoid(pre) - self._release)
        slots = len(self._history)
        self._history[tick % slots] = self._release
        arrival = self._route(self._history[(tick - self._delay) % slots])
        self._conductance += self._receptor_step * (arrival - self._conductance)
        self.tick = next_tick

    def checkpoint(self):
        return OrtCheckpoint(self.config_sha256, self.tick, self._release.copy(),
                             self._history.copy(), self._conductance.copy())

    def restore(self, state):
        if not isinstance(state, OrtCheckpoint) or state.config_sha256 != self.config_sha256:
            raise ValueError("Ort checkpoint configuration differs")
        tick = _tick(state.tick)
        for actual, original, ceiling in (
                (state.release, self._release, 1.),
                (state.history, self._history, 1.),
                (state.conductance, self._conductance, self._max_conductance)):
            if (not isinstance(actual, np.ndarray) or actual.dtype != original.dtype or
                    actual.shape != original.shape or not np.isfinite(actual).all() or
                    np.any(actual < 0) or np.any(actual > ceiling)):
                raise ValueError("restricted Ort checkpoint state is invalid")
        self._release[:] = state.release
        self._history[:] = state.history
        self._conductance[:] = state.conductance
        self.tick = tick
