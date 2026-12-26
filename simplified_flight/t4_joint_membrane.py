"""Passive T4 membrane with simultaneous graded conductances."""

import argparse
import json
import math

import numpy as np


def _exponential_response(rate_step):
    return np.divide(-np.expm1(-rate_step), rate_step, out=np.ones_like(rate_step), where=rate_step != 0.)


def passive_step(voltage_mv, *, dt_ms, capacitance_pf, leak_ns, leak_reversal_mv,
                 conductance_ns, reversal_mv, current_pa=0.0):
    """Return the exact voltage after a step with constant conductances and current.

    The last axis of conductance_ns and reversal_mv selects receptors. Their
    remaining axes and all other arguments broadcast over cells or trials.
    Use empty receptor arrays for a leak-only step. A positive external
    current depolarizes the membrane. Values at the input are left intact.
    """
    voltage, dt, capacitance, leak, leak_reversal, current = (
        np.asarray(value, dtype=np.float64) for value in
        (voltage_mv, dt_ms, capacitance_pf, leak_ns, leak_reversal_mv, current_pa)
    )
    conductance, reversal = np.broadcast_arrays(
        np.atleast_1d(np.asarray(conductance_ns, dtype=np.float64)),
        np.atleast_1d(np.asarray(reversal_mv, dtype=np.float64)),
    )
    if not all(np.isfinite(value).all() for value in
               (voltage, dt, capacitance, leak, leak_reversal, current, conductance, reversal)):
        raise ValueError("passive membrane inputs must be finite")
    if np.any(dt <= 0.) or np.any(capacitance <= 0.) or np.any(leak < 0.) or np.any(conductance < 0.):
        raise ValueError("positive time and capacitance and nonnegative conductances are required")

    # nS × mV = pA, nS / pF = 1/ms.
    charge_factor = dt / capacitance
    total_conductance = leak + np.sum(conductance, axis=-1)
    initial_current = current + leak * (leak_reversal - voltage)
    initial_current = initial_current + np.sum(conductance * (reversal - voltage[..., None]), axis=-1)
    rate_step = charge_factor * total_conductance
    return voltage + charge_factor * _exponential_response(rate_step) * initial_current


def decaying_current_delta_mv(*, dt_ms, capacitance_pf, total_conductance_ns,
                             initial_current_pa, decay_tau_ms):
    """Return the exact voltage contribution of I(0) exp(-t / tau) over one step.

    All arguments broadcast over cells or trials. Add the return value to
    passive_step evaluated without this current. The total conductance for
    this step includes leak and all constant graded receptor conductances.
    For a legacy LIF trace S in mV, use I(0) = S * C / tau_m_legacy.
    """
    dt, capacitance, conductance, current, decay_tau = (
        np.asarray(value, dtype=np.float64)
        for value in (dt_ms, capacitance_pf, total_conductance_ns, initial_current_pa, decay_tau_ms)
    )
    if not all(np.isfinite(value).all() for value in (dt, capacitance, conductance, current, decay_tau)):
        raise ValueError("decaying current inputs must be finite")
    if np.any(dt <= 0.) or np.any(capacitance <= 0.) or np.any(conductance < 0.) or np.any(decay_tau <= 0.):
        raise ValueError("positive time and capacitance and nonnegative conductance are required")

    # Factor out the slower exponential so the equal-rate limit is regular.
    charge_factor = dt / capacitance
    membrane_step = conductance * charge_factor
    source_step = dt / decay_tau
    attenuation = np.exp(-np.minimum(membrane_step, source_step))
    return current * charge_factor * attenuation * _exponential_response(np.abs(membrane_step - source_step))


def _self_check():
    """Exercise coincident excitation and disinhibition with synthetic inputs."""
    # Rows select excitation, columns select withdrawal of inhibition.
    conductance = np.array([[[0., 2.], [0., .25]], [[1.5, 2.], [1.5, .25]]])
    config = {"capacitance_pf": 12., "leak_ns": 1., "leak_reversal_mv": -54.,
              "conductance_ns": conductance, "reversal_mv": [-20., -72.]}
    start = -66.  # equilibrium with leak and 2 nS of inhibition
    duration = 8.
    voltage = passive_step(start, dt_ms=duration, **config)
    midpoint = passive_step(start, dt_ms=duration / 2., **config)
    final = passive_step(midpoint, dt_ms=duration / 2., **config)
    np.testing.assert_allclose(final, voltage, atol=2e-14, rtol=0.)
    interaction = voltage[1, 1] - voltage[1, 0] - voltage[0, 1] + voltage[0, 0]
    assert interaction > 0., "coincident inputs should have a supralinear effect"

    # Matched current-clamp trials. The finite-duration response includes
    # membrane charging, so it approaches, but need not equal, 1 / total_g.
    clamp_mv = passive_step(start, dt_ms=duration, current_pa=np.array([-1., 1.])[:, None, None], **config)
    finite_rin = (clamp_mv[1] - clamp_mv[0]) / 2.
    total_conductance = config["leak_ns"] + conductance.sum(axis=-1)
    expected_rin = -np.expm1(-duration * total_conductance / config["capacitance_pf"]) / total_conductance
    np.testing.assert_allclose(finite_rin, expected_rin, atol=1e-14, rtol=0.)
    assert np.all(finite_rin[:, 1] > finite_rin[:, 0]), "withdrawal should increase input resistance"

    np.testing.assert_equal(passive_step(-54., dt_ms=2., capacitance_pf=4., leak_ns=0.,
                                         leak_reversal_mv=-54., conductance_ns=[], reversal_mv=[],
                                         current_pa=3.), -52.5)
    return {"voltage_mv": voltage.tolist(), "interaction_mv": float(interaction),
            "finite_input_resistance_gohm": finite_rin.tolist(),
            "max_halving_difference_mv": float(np.max(np.abs(final - voltage)))}


def _check_decaying_current():
    """Compare the analytic contribution with direct integration and the old LIF law."""
    duration, capacitance, decay_tau = 3.7, 13., 5.
    conductance = np.array([0., .7, 2.6, 2.6 * (1. - 1e-11), 2.6 * (1. + 1e-11), 45.])
    current = np.array([11., -9., 18., 18., 18., 23.])
    result = decaying_current_delta_mv(dt_ms=duration, capacitance_pf=capacitance,
                                       total_conductance_ns=conductance, initial_current_pa=current,
                                       decay_tau_ms=decay_tau)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    time = .5 * duration * (nodes + 1.)
    impulse = np.exp(-(duration - time) * conductance[:, None] / capacitance)
    forcing = current[:, None] * np.exp(-time / decay_tau) / capacitance
    integral = .5 * duration * ((impulse * forcing) @ weights)
    np.testing.assert_allclose(result, integral, atol=1e-14, rtol=1e-14)

    legacy_errors = []
    for step, membrane, synapse in ((.1, 20., 5.), (.1, 5., 20.), (.1, 20., 20.),
                                     (.1, 20., 20. * (1. + 1e-11))):
        a, b = math.exp(-step / membrane), math.exp(-step / synapse)
        z = (step / membrane) * ((membrane - synapse) / synapse)
        if abs(z) < 1e-4:
            c = a * (step / membrane) * (1. if z == 0. else -math.expm1(-z) / z)
        else:
            c = (a - b) * synapse / (membrane - synapse)
        trace, rest, start = 8., -52., -51.
        leak = capacitance / membrane
        static = passive_step(start, dt_ms=step, capacitance_pf=capacitance, leak_ns=leak,
                              leak_reversal_mv=rest, conductance_ns=[], reversal_mv=[])
        delta = decaying_current_delta_mv(dt_ms=step, capacitance_pf=capacitance,
                                          total_conductance_ns=leak, initial_current_pa=trace * leak,
                                          decay_tau_ms=synapse)
        np.testing.assert_allclose(delta, c * trace, atol=1e-15, rtol=1e-14)
        np.testing.assert_allclose(static + delta, rest + a * (start - rest) + c * trace, atol=1e-14, rtol=0.)
        legacy_errors.append(abs(float(delta - c * trace)))
    return {"quadrature_cases": len(result), "legacy_cases": len(legacy_errors),
            "max_quadrature_error_mv": float(np.max(np.abs(result - integral))),
            "max_legacy_current_error_mv": max(legacy_errors)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-decaying-current", action="store_true")
    args = parser.parse_args()
    result = _check_decaying_current() if args.check_decaying_current else _self_check()
    print(json.dumps(result, indent=2, allow_nan=False))
