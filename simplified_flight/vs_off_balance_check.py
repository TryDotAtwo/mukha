"""Test fixed OFF conductance traces for the two motion signs and the LPi sign."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .t5_vs_opponency import ACH_REVERSAL_MV, DT_MS, GLUCL_REVERSAL_MV, MEMBRANE_TAU_MS, REST_MV
from .vs_native_off_replay import LEAK, READOUT, TONIC_OVER_LEAK, digest


INPUT_SHA = "33631f7bf465c75fc18469aaaf963c6d62a76ad851536aaf5c6a1004d5cce94e"
DRIVING_FORCE_MV = np.array([ACH_REVERSAL_MV - REST_MV, GLUCL_REVERSAL_MV - REST_MV])
TOTAL_REST_RATE = LEAK * (1. + 2. * TONIC_OVER_LEAK)


def exact_response(delta_g, glu_scale):
    scaled = delta_g * [1., glu_scale]
    total_rate = TOTAL_REST_RATE + scaled.sum(axis=1)
    if np.any(scaled + LEAK * TONIC_OVER_LEAK < 0.):
        raise ValueError("scaled trace has negative conductance")
    retained = np.exp(-DT_MS * total_rate)
    source = (scaled @ DRIVING_FORCE_MV) / total_rate
    result = np.empty(len(source))
    voltage = 0.
    for k, (a, v_eq) in enumerate(zip(retained, source, strict=True)):
        voltage = a * voltage + (1. - a) * v_eq
        result[k] = voltage
    return result


def prefix_bounds(drive):
    """For exp. retention a, the mean has the sign of sum(c[k] * a**k).

    c[k] is the sum of input over the observation window shifted k ticks back.
    The polynomial equals a nonnegative combination of its coefficient prefix
    sums for 0 <= a <= 1. Strict prefix signs suffice for a fixed sign.
    """
    lag = np.arange(len(drive))
    accumulated = np.r_[0., np.cumsum(drive)]
    coeff = accumulated[np.maximum(READOUT.stop - lag, 0)] - accumulated[np.maximum(READOUT.start - lag, 0)]
    prefixes = np.cumsum(coeff)
    return [float(prefixes.min()), float(prefixes.max())]


def analyze(parent):
    index = parent / "result.json"
    traces = parent / "traces.npz"
    if digest(index) != INPUT_SHA:
        raise ValueError("wrong parent OFF replay")
    meta = json.loads(index.read_bytes())
    if meta["traces_sha256"] != digest(traces):
        raise ValueError("wrong parent conductance bytes")
    with np.load(traces, allow_pickle=False) as archive:
        still = archive["still"]
        if still.shape != (READOUT.stop, 3) or np.any(still):
            raise ValueError("still control must have zero response and conductance changes")
        drives, conductances, reproduction = {}, {}, {}
        for direction in ("down", "up"):
            g, held = archive[direction], archive[direction + "_held"]
            if (g.shape != still.shape or held.shape != g.shape or not np.isfinite(g).all()
                    or not np.array_equal(g[:, 1], held[:, 1]) or np.any(held[:, 2])):
                raise ValueError("control must hold LPi on its tonic background and preserve ACh")
            conductances[direction] = g[:, 1:]
            drives[direction] = g[:, 1:] * DRIVING_FORCE_MV
            errors = {label: float(np.max(np.abs(exact_response(g[:, 1:], scale) - trace[:, 0])))
                      for label, scale, trace in (("intact", 1., g), ("LPi_held", 0., held))}
            if max(errors.values()) > 1e-12:
                raise ValueError(f"cannot reconstruct original {direction} VS response")
            reproduction[direction] = errors

    prefixes = {direction: {route: prefix_bounds(drive[:, column])
                            for column, route in enumerate(("ACh", "LPi_GluCl"))}
                for direction, drive in drives.items()}
    settings = []
    for tau in (10., 1. / TOTAL_REST_RATE, MEMBRANE_TAU_MS):
        retention = np.exp(-DT_MS / tau)
        means = {direction: lfilter([tau * (1. - retention)], [1., -retention], drive, axis=0)[READOUT].mean(axis=0)
                 for direction, drive in drives.items()}
        if any(not (a < 0. < g) for a, g in means.values()):
            raise ValueError("balance interval requires opposing contributions in both directions")
        down, up = (-means[direction][0] / means[direction][1] for direction in ("down", "up"))
        settings.append({"membrane_tau_ms": tau, "unit_response_mv_ACh_LPi": {k: v.tolist() for k, v in means.items()},
                         "ratio_gt_for_down_positive": float(down), "ratio_lt_for_up_negative": float(up)})

    nominal = settings[1]
    scale = .5 * (nominal["ratio_gt_for_down_positive"] + nominal["ratio_lt_for_up_negative"])
    exact = {}
    for direction, g in conductances.items():
        dynamic = exact_response(g, scale)[READOUT]
        held = exact_response(g, 0.)[READOUT]
        exact[direction] = {"mean_vs_mv": float(dynamic.mean()), "mean_lpi_effect_mv": float((dynamic - held).mean())}
    return {"scope": "Fixed right OFF conductance waveforms at VS 10112, no change to release or graph",
            "graph_sha256": meta["graph_sha256"], "parent_result_sha256": INPUT_SHA,
            "parent_trace_sha256": meta["traces_sha256"], "program_sha256": digest(Path(__file__)),
            "window_ms": meta["mean_window_ms"], "archive_reproduction_max_error_mv": reproduction,
            "lti_coefficient_prefix_min_max_mv_per_ms": prefixes, "linearized_balance": settings,
            "up_lpi_depolarizes_for_all_positive_single_exponentials_linearized": prefixes["up"]["LPi_GluCl"][0] > 0.,
            "diagnostic_ratio": scale, "exact_response_at_diagnostic_ratio": exact,
            "directional_VS_signs_at_diagnostic_ratio": exact["down"]["mean_vs_mv"] > 0. > exact["up"]["mean_vs_mv"],
            "up_lpi_inhibition_at_diagnostic_ratio": exact["up"]["mean_lpi_effect_mv"] < 0.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(analyze(args.parent), indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as out:
        out.write(result)


if __name__ == "__main__":
    main()
