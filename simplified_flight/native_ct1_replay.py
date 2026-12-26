"""Test a local CT1/Rdl candidate on archived full-graph Tm/T5 voltage.

This replay changes only T5 driving force. It holds the recorded point-synapse
inputs and Tm trajectories fixed, and does not model CT1 feedback to Tm.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .t5_ct1_local import (CT1_LENGTHS_UM, CT1_TAU_MS, INHIBITORY_CONDUCTANCE,
                          INPUT_SHA, PREFERRED, T5, metrics)


PARENT_SHA = "002e50d09927ca1227c0a5f2b12252bbdf71a74ff6435b5e94f9adb87d0dbad0"
# Candidate constants of the pinned point/graded runtime, in ms and mV.
REST, THRESHOLD, TAU_M, TAU_S = -52., -45., 20., 5.
TM_RELEASE_TAU, TM_RISE, RATE_PER_CONTACT = 2., 2., .0001
E_CL = -80.
NAMES = ("up", "down", "still")


def pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong input digest for {path}")
    return data


def filtered_deviation(signal, dt_ms, tau_ms):
    return lfilter([-np.expm1(-dt_ms / tau_ms)], [1., -np.exp(-dt_ms / tau_ms)], signal, axis=0)


def delay_signal(signal, ticks):
    output = np.zeros_like(signal)
    output[ticks:] = signal[:-ticks]
    return output


def input_to_ct1(voltage, selected, distances, length, delay, tau, dt):
    """Use the previous observed source value and two transmission delays."""
    # The placeholder column represents unobserved inputs at tonic release.
    release = .5 * np.tanh(.5 * (voltage - REST) / TM_RISE)
    release = filtered_deviation(release, dt, TM_RELEASE_TAU)
    release = np.column_stack((release, np.zeros(len(release))))
    weights = np.exp(-distances / length)
    bouton_drive = (release[:, selected] * weights).mean(axis=2)
    delayed = delay_signal(bouton_drive.mean(axis=1), delay)
    return .5 + filtered_deviation(delayed, dt, tau)


def missing_release_radius(selected, distances, n_observed, length, dt, n_tick, start, delay, tau):
    """Worst case when every absent source stays at one release extreme after start."""
    weights = np.exp(-distances / length)
    missing = np.where(selected == n_observed, weights, 0.)
    normalized = missing.sum() / weights.size
    source = np.zeros(n_tick)
    source[start:] = .5 * normalized
    arrived = delay_signal(filtered_deviation(source, dt, TM_RELEASE_TAU), delay)
    return filtered_deviation(arrived, dt, tau), float(1. - missing.sum() / weights.sum())


def point_map(native, synapse, contacts, dt):
    """Infer the affine excitatory step from the recorded no-Rdl trajectory."""
    leak = np.exp(-dt / TAU_M)
    coupling = (leak - np.exp(-dt / TAU_S)) * TAU_S / (TAU_M - TAU_S)
    preceding = np.r_[REST, native[:-1]]
    before = REST + leak * (preceding - REST) + coupling * np.r_[0., synapse[:-1]]
    max_rate = contacts * RATE_PER_CONTACT
    tonic = -REST * -np.expm1(-dt * .5 * max_rate)
    fraction = (native - before + tonic) / -before
    upper = -np.expm1(-dt * max_rate)
    if (np.any(before >= THRESHOLD) or np.any(fraction < -1e-12) or np.any(fraction > upper + 1e-12)):
        raise ValueError("recorded T5 is not a subthreshold point+excitation step")
    return leak * (1. - fraction)


def apply_rdl(native, slope, release, scale, dt):
    if np.any((release < 0.) | (release > 1.)):
        raise ValueError("CT1 release is outside its normalized range")
    rate = scale / TAU_M
    fraction = -np.expm1(-dt * rate * release)
    tonic = (E_CL - REST) * -np.expm1(-dt * rate * .5)
    result = np.empty_like(native)
    difference = 0.
    for t, base in enumerate(native):
        voltage = base + slope[t] * difference
        if voltage <= E_CL:
            raise ValueError("monotonic inhibition assumption does not hold for this clamp")
        result[t] = voltage + (E_CL - voltage) * fraction[t] - tonic
        difference = result[t] - base
    if np.any(result >= THRESHOLD) or not np.isfinite(result).all():
        raise ValueError("candidate left the subthreshold replay regime")
    return result


def run(parent_dir, slice_path):
    parent = json.loads(pinned(parent_dir / "result.json", PARENT_SHA))
    anatomy = json.loads(pinned(slice_path, INPUT_SHA))
    if parent["engineering_pass"] is not True or anatomy["graph_sha256"] != parent["graph_sha256"]:
        raise ValueError("expected the passed T5 transmission experiment on the same graph")
    dt = parent["dt_ms"]
    n_tick = parent["window_ticks"]
    # All graded stages sample before delivery at each tick; the Tm trace is post-delivery.
    delay = 2 * ((parent["earliest_causal_t5_tick"] - parent["exposure_ticks"] - 2) // 3) + 1
    monitors = parent["monitor_order"]
    tm_bodies = [body for body in monitors if str(body) in anatomy["sources"]]
    tm_columns = [monitors.index(body) for body in tm_bodies]
    t5_columns = [monitors.index(int(body)) for body in T5]
    coverage, arrays = {}, {}
    by_body = {}
    with np.load(BytesIO(pinned(parent_dir / "traces.npz", parent["traces_sha256"])), allow_pickle=False) as traces:
        source_v = {name: traces[f"{name}_point_voltage"][:, tm_columns] for name in NAMES}
        if any(traces[f"{name}_spikes"][:, tm_columns + t5_columns].any() for name in NAMES):
            raise ValueError("spiking Tm or T5 invalidates this subthreshold replay")
        if any(v.shape != (n_tick, len(tm_bodies)) or not np.isfinite(v).all() for v in source_v.values()):
            raise ValueError("unexpected Tm trace layout")
        tm_index = {body: i for i, body in enumerate(tm_bodies)}
        for body, column in zip(T5, t5_columns):
            native = {name: traces[f"{name}_point_voltage"][:, column] for name in NAMES}
            contacts = sum(count for _, target, count in parent["t5_route"] if target == int(body))
            selected_sites = list(anatomy["sites"][body].values())
            selected = np.array([[tm_index.get(p["body"], len(tm_bodies)) for p in site]
                                 for site in selected_sites])
            distances = np.array([[np.inf if p["length_um"] is None else p["length_um"] for p in site]
                                  for site in selected_sites])
            coverage[body] = {"outputs": len(selected), "input_slots": int(selected.size),
                              "observed_slots": int(np.count_nonzero(selected < len(tm_bodies))),
                              "distinct_missing_bodies": sorted({p["body"] for site in selected_sites for p in site
                                                                  if p["body"] not in tm_index})}
            slopes = {name: point_map(v, traces[f"{name}_point_synapse"][:, column], contacts, dt)
                      for name, v in native.items()}
            preferred = PREFERRED[body]
            opposite = "down" if preferred == "up" else "up"
            off = metrics({name: native[name] - native["still"] for name in ("up", "down")}, preferred, dt_ms=dt)
            if off != parent["direction"][body]:
                raise ValueError("the zero-conductance control differs from the full-graph baseline")
            rows = by_body[body] = []
            start = parent["exposure_ticks"]
            for length, tau in product(CT1_LENGTHS_UM, CT1_TAU_MS):
                inputs = {name: input_to_ct1(v, selected, distances, length, delay, tau, dt)
                          for name, v in source_v.items()}
                radius, covered = missing_release_radius(selected, distances, len(tm_bodies), length, dt,
                                                         n_tick, start, delay, tau)
                for g in INHIBITORY_CONDUCTANCE:
                    result = {name: apply_rdl(v, slopes[name], inputs[name], g, dt) for name, v in native.items()}
                    on = metrics({name: result[name] - result["still"] for name in ("up", "down")}, preferred,
                                 dt_ms=dt)
                    block = {name: off["peak_mV"][name] - on["peak_mV"][name] for name in ("up", "down")}
                    contrast = block[opposite] - block[preferred]
                    high_pd = apply_rdl(native[preferred], slopes[preferred], inputs[preferred] - radius, g, dt)
                    low_nd = apply_rdl(native[opposite], slopes[opposite], inputs[opposite] + radius, g, dt)
                    best = metrics({preferred: high_pd - result["still"], opposite: low_nd - result["still"]},
                                   preferred, dt_ms=dt)
                    if (np.any(high_pd < result[preferred]) or np.any(low_nd > result[opposite]) or
                            best["pd_nd_peak_index"] < on["pd_nd_peak_index"]):
                        raise ValueError("CT1 interval does not enclose the measured-source trajectory")
                    max_contrast = (off["peak_mV"][opposite] - off["peak_mV"][preferred] +
                                    best["peak_mV"][preferred] - best["peak_mV"][opposite])
                    rows.append({"t5": body, "length_um": length, "tau_ms": tau, "strength_over_leak": g,
                                 "covered_cable_weight_fraction": covered, "rdl_on": on,
                                 "nd_minus_pd_peak_disinhibition_mv": contrast,
                                 "passes_both_criteria": on["passes_direction"] and contrast > 0.,
                                 "missing_source_index_upper_bound": best["pd_nd_peak_index"],
                                 "missing_source_disinhibition_upper_bound_mv": max_contrast,
                                 "missing_source_could_pass": best["passes_direction"] and max_contrast > 0.})
                    if (length, tau, g) == (5., 20., .15):
                        for name in NAMES:
                            arrays[f"{body}_{name}_rdl_on_mv"] = result[name]
                            arrays[f"{body}_{name}_rdl_off_mv"] = native[name]
                            arrays[f"{body}_{name}_ct1_release"] = inputs[name]
            # Nonzero route, exact no-intervention and tonic fixed-point controls.
            if (np.max(np.abs(arrays[f"{body}_up_ct1_release"] - arrays[f"{body}_still_ct1_release"])) < 1e-9 or
                    not np.array_equal(apply_rdl(native["up"], slopes["up"], np.ones(n_tick), 0., dt), native["up"]) or
                    not np.array_equal(apply_rdl(np.full(n_tick, REST), slopes["still"],
                                                 np.full(n_tick, .5), .15, dt), np.full(n_tick, REST))):
                raise ValueError("the local CT1 current or one of its null controls is untested")

    summary = {}
    for body, profiles in by_body.items():
        summary[body] = {"passing_profiles": sum(row["passes_both_criteria"] for row in profiles),
                         "direction_index_range": [float(reduce(r["rdl_on"]["pd_nd_peak_index"] for r in profiles))
                                                   for reduce in (min, max)],
                         "nd_disinhibition_range_mv": [float(reduce(r["nd_minus_pd_peak_disinhibition_mv"]
                                                                    for r in profiles)) for reduce in (min, max)],
                         "max_index_with_missing_bound": max(row["missing_source_index_upper_bound"] for row in profiles),
                         "profiles_not_ruled_out_by_missing_bound": sum(row["missing_source_could_pass"] for row in profiles)}
    shared = list(zip(*(by_body[body] for body in T5), strict=True))
    joint = sum(all(row["passes_both_criteria"] for row in group) for group in shared)
    joint_missing = sum(all(row["missing_source_could_pass"] for row in group) for group in shared)
    return {"schema": "mukha.t5-native-ct1-replay.v2", "graph_sha256": parent["graph_sha256"],
            "native_result_sha256": PARENT_SHA, "native_traces_sha256": parent["traces_sha256"],
            "anatomy_sha256": INPUT_SHA, "ct1_body": anatomy["ct1_body"], "dt_ms": dt, "ticks": n_tick,
            "delay_ticks": delay, "coverage": coverage, "profiles": sum(by_body.values(), []), "summary": summary,
            "matching_passing_profiles": joint, "matching_profiles_not_ruled_out_by_missing_bound": joint_missing,
            "biological_acceptance": False}, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "slice", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result, traces = run(args.parent, args.slice)
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = args.output / "traces.npz"
    np.savez_compressed(arrays, **traces)
    result["replay_traces_sha256"] = sha256(arrays.read_bytes()).hexdigest()
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"same_profile_both": result["matching_passing_profiles"],
                      "same_profile_not_excluded": result["matching_profiles_not_ruled_out_by_missing_bound"],
                      "summary": result["summary"]}))


if __name__ == "__main__":
    main()
