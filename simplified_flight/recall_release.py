"""Can erasing just m at recall affect the signed gamma1 release?

All bounds refer to binary spike trains starting from the usual zero
x,c,m,drive. Nothing is inferred about distinct trajectories before
the fork. This module never advances the pilot or changes its arrays.
"""
import json
import math
import platform

import numpy as np

from .learning_gate import DELAY_NS, MODEL_TICK_NS
from .live_gamma1 import H, GROUPS, DELAY, coefficients, emit


# exp(-z) >= 1-z. Below the midpoint towards the predecessor of one,
# rounding to nearest in binary64 gives one. This is one-sided.
HALF_GAP = (1. - math.nextafter(1., 0.)) / 2.


def _up(x):
    if not math.isfinite(x) or x < 0:
        raise ArithmeticError("nonfinite or negative input to positive enclosure")
    return math.nextafter(x, math.inf)


def _invariant(a, b):
    """Find and verify an FP64 invariant for y' <= a*y + b, y(0)=0."""
    if not 0. < a < 1. or not b > 0.:
        raise ValueError("requires passive contraction and positive source")
    cap = _up(b / (1. - a))
    while True:
        value = _up(_up(cap * a) + b)
        if value <= cap:
            return cap
        # Increase by the observed slack propagated through the same
        # geometric series. Only the inequality above certifies the cap.
        cap = _up(cap + (value - cap) / (1. - a))


def delay_bound(p, coef, ticks):
    """Outward at every operation, using the actual stored coefficients."""
    ax, bc, dm, rr, one_bc, ca, cab = map(float, coef)
    u, eta, gain = map(float, p[4:])
    if not (0 < u <= 1 and 0 < rr < 1 and ca >= cab > 0 and eta > 0 and gain > 0
            and 0 < dm < 1 and 0 < one_bc < 1 and type(ticks) is int and ticks >= 0):
        raise ValueError("unsupported local release or clock")
    drive = _up(gain / H)
    x = _invariant(ax, 1.)
    c = _invariant(bc, _up(drive * one_bc))
    exposure = _up(x * _up(_up(c * cab) + _up(drive * _up(ca - cab))))
    m = _invariant(dm, _up(eta * exposure))
    rest = m
    first = 0 if m < HALF_GAP else None
    for t in range(1, ticks + 1):
        z = _up(rest * dm)
        if first is None and z < HALF_GAP:
            first = t
        if z >= rest:
            # A fixed upper enclosure remains valid even near underflow.
            break
        rest = z
    return dict(x=x, c=c, drive=drive, m=m, passive_updates=ticks,
                m_at_fork_upper=rest, first_certified_update=first,
                invisible_if_exp_rounded_to_nearest=rest < HALF_GAP)


def expression_probe(state, groups, params, coeff, tick):
    """Counterfactual single emissions on copies. All resources stay matched.

    A candidate at each contact is tested independently. These events are
    never injected into the delay ring of the live simulation.
    """
    n = len(groups)
    src = np.zeros(n, np.intp)
    teach = np.ones(n, np.intp)
    src.flags.writeable = teach.flags.writeable = False
    spike = np.array([True, False])
    def release(keep):
        copy = state.copy()
        if not keep:
            copy[:, 2] = 0.
        ring = np.zeros((DELAY, n))
        emit(tick, False, src, teach, groups, params, coeff, copy, ring, spike)
        return ring[tick % DELAY], copy[:, 3]
    keep, rk = release(True)
    erase, re = release(False)
    return dict(hypothetical_single_spike=True, pairs=n,
                changed_release_pairs=int(np.count_nonzero(keep != erase)),
                changed_resource_pairs=int(np.count_nonzero(rk != re)),
                max_abs_release_delta=float(np.max(np.abs(keep - erase))))


def profile_report():
    ticks, rem = divmod(DELAY_NS, MODEL_TICK_NS)
    if rem or ticks < 1 or H != MODEL_TICK_NS / 1e9:
        raise ValueError("clock differs from release rule")
    p = GROUPS.copy()
    coef = coefficients(p)
    k = np.arange(len(p), dtype=np.intp)
    k.flags.writeable = p.flags.writeable = coef.flags.writeable = False
    # Even if the first update were skipped at absolute tick zero.
    bounds = [delay_bound(group, c, ticks - 1) for group, c in zip(p, coef, strict=True)]
    def test(mark):
        state = np.zeros((len(p), 5))
        state[:, 2] = mark
        state[:, 3] = 1.
        # Positive clock. The next binary emission obeys the actual
        # passive update before expression.
        return expression_probe(state, k, p, coef, ticks)
    endpoint = test([b["m_at_fork_upper"] for b in bounds])
    control = test(1.)  # dimensionless mark of one exponential unit
    if control["changed_release_pairs"] != len(p):
        raise ArithmeticError("insensitive emission assay")
    silent = all(b["invisible_if_exp_rounded_to_nearest"] for b in bounds)
    if silent and (endpoint["changed_release_pairs"] or endpoint["changed_resource_pairs"]):
        raise ArithmeticError("actual endpoint incompatible with rounded exponential bound")
    return dict(scope="erase only m at the end of passive delay, common entire state otherwise",
                delay_ticks=ticks, step_s=H, parameters=p.tolist(), coefficients=coef.tolist(),
                half_gap_below_one=HALF_GAP, enclosure=bounds, compiled_endpoint=endpoint,
                compiled_one_efold_control=control, libc=platform.libc_ver(), machine=platform.machine(),
                all_groups_silent_under_nearest_exp=silent,
                verdict=("late_mark_erasure_uninformative_under_nearest_exp" if silent
                         else "cannot_exclude_an_effect_from_the_upper_bound"),
                network_delay_simulated=False, biological_acceptance=False)


if __name__ == "__main__":
    print(json.dumps(profile_report(), indent=2, allow_nan=False))
