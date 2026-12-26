"""Effective Gruntman T5 observer for calibration on single bars.

Coordinates are the authors' column indices. Time constants and event times
are in ms. The normalized input gains cannot be assigned to graph contacts.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Pathway:
    rise_ms: float
    decay_ms: float
    gain: float
    center: float
    sigma: float


@dataclass(frozen=True)
class T5Observer:
    excite: Pathway
    inhibit: Pathway | None


def step_response(elapsed_ms, rise_ms, decay_ms):
    """Unit step through two successive first-order conductance filters."""
    t = np.maximum(elapsed_ms, 0.)
    rise = np.exp(-t / rise_ms)
    decay = np.exp(-t / decay_ms)
    rate_difference = 1 / decay_ms - 1 / rise_ms
    z = t * rate_difference
    kernel = np.empty_like(t)
    small = np.abs(z) < 1e-4
    zsmall = z[small]
    kernel[small] = decay[small] * (t[small] / decay_ms) * (1 + zsmall / 2 + zsmall**2 / 6)
    if not np.all(small):
        kernel[~small] = (rise[~small] - decay[~small]) / (decay_ms * rate_difference)
    return np.maximum(-np.expm1(-t / decay_ms) - kernel, 0.)


class StimulusDesign:
    """Precompute time differences once for a set of rectangular contrast events."""

    def __init__(self, conditions):
        self.lengths = [len(item.time_ms) for item in conditions]
        if not self.lengths or min(self.lengths) < 1:
            raise ValueError('expected nonempty T5 stimuli and sampling times')
        max_intervals = max(len(item.intervals) for item in conditions)
        self.position = np.zeros((sum(self.lengths), max_intervals))
        self.on_age = np.zeros_like(self.position)
        self.off_age = np.zeros_like(self.position)
        offset = 0
        for item, length in zip(conditions, self.lengths):
            intervals = np.asarray(item.intervals, dtype=np.float64).reshape(-1, 3)
            position, onset, offset_time = intervals.T
            times = np.asarray(item.time_ms, dtype=np.float64)
            if (times.shape != (length,) or not np.isfinite(times).all() or
                    np.any(np.diff(times) <= 0) or not np.isfinite(intervals).all() or
                    np.any(offset_time <= onset) or np.any(onset < times[0])):
                raise ValueError('T5 stimulus history or observation time differs')
            end = offset + length
            self.position[offset:end, :len(intervals)] = position
            self.on_age[offset:end, :len(intervals)] = times[:, None] - onset
            self.off_age[offset:end, :len(intervals)] = times[:, None] - offset_time
            offset = end

    def _conductance(self, channel):
        active = (step_response(self.on_age, channel.rise_ms, channel.decay_ms) -
                  step_response(self.off_age, channel.rise_ms, channel.decay_ms))
        weights = channel.gain * np.exp(-.5 * np.square((self.position - channel.center) / channel.sigma))
        return np.sum(weights * active, axis=1)

    def predict(self, model):
        ge = self._conductance(model.excite)
        gi = np.zeros_like(ge) if model.inhibit is None else self._conductance(model.inhibit)
        # This is the source's quasi-static voltage observation. Its unused
        # parameter named tau does not enter the four conductance equations.
        return (65. * ge - 9. * gi) / (1. + ge + gi)

    def traces(self, model):
        return np.split(self.predict(model), np.cumsum(self.lengths)[:-1])


# Positive width avoids the singular Gaussian at zero. Other bounds match the
# effective parameters of optimize_model.m after converting the scaled times.
EXCITE_BOUNDS = ((1., 1., 0., -5., .02), (400., 400., 10., 5., 10.))
INHIBIT_BOUNDS = ((1., 1., 0., -5., .02), (400., 400., 10., 10., 10.))
EXCITE_SEEDS = ((12., 40., .18, 0., 2.), (25., 12., .5, 1., 1.5), (45., 70., .2, -1., 3.))
INHIBIT_SEEDS = ((22., 90., .35, 2., 2.), (55., 16., .7, -1., 2.5), (9., 150., .25, 0., 4.))


def calibrate(conditions, observed_mv, *, inhibition):
    """Fit once on the locked stationary subset, choosing starts by train SSE."""
    design = StimulusDesign(conditions)
    observed = np.concatenate(observed_mv).astype(np.float64)
    if observed.shape != (sum(design.lengths),) or not np.isfinite(observed).all():
        raise ValueError('T5 calibration data do not match the stimulus design')

    def unpack(p):
        return T5Observer(Pathway(*map(float, p[:5])), Pathway(*map(float, p[5:])) if inhibition else None)

    def residual(p):
        return design.predict(unpack(p)) - observed

    bounds = tuple(a + b if inhibition else a for a, b in zip(EXCITE_BOUNDS, INHIBIT_BOUNDS))
    fits = []
    for seed_e, seed_i in zip(EXCITE_SEEDS, INHIBIT_SEEDS):
        initial = seed_e + seed_i if inhibition else seed_e
        fits.append(least_squares(residual, initial, bounds=bounds, max_nfev=200,
                                 x_scale='jac', ftol=1e-7, xtol=1e-7, gtol=1e-7))
    converged = [r for r in fits if r.success and np.isfinite(r.cost)]
    if not converged:
        raise RuntimeError('all predeclared T5 calibration starts failed to converge')
    best = min(converged, key=lambda result: result.cost)
    return unpack(best.x), {'rmse_mv': float(np.sqrt(2 * best.cost / len(observed))),
                           'starts': [{'status': int(r.status), 'evaluations': int(r.nfev)} for r in fits]}
