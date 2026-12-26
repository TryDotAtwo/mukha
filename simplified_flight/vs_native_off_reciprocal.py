"""Replay pinned right OFF T5 voltages through the audited LPi neighborhood."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import vs_native_off_replay as parent_model
from .vs_native_off_replay import (
    ACH_REVERSAL_MV, DELAY_TICKS, DT_MS, GLUCL_REVERSAL_MV, GRAPH_ID, LEAK,
    PARENT_SHA, READOUT, REST_MV, THRESHOLD_MV, TONIC_OVER_LEAK, digest, membrane, owner,
)


FEEDBACK_SHA = "2c50ee01de63f65caa1fbbb6ef86862d15628f356947b443f6ac165e485a600c"
FORWARD_SHA = "33631f7bf465c75fc18469aaaf963c6d62a76ad851536aaf5c6a1004d5cce94e"
FORWARD_ROUTES = ("T5d_to_VS", "T5c_to_LPi34", "T5d_to_LPi43")
LOCAL_ROUTES = ("LPi34_to_LPi43", "LPi43_to_LPi34", "LPi34_to_VS")
MODES = {
    "no_reciprocal": (False, False),
    "both_tonic": (False, False),
    "wt_reciprocal": (True, True),
    "lpi34_to_lpi43_tonic": (False, True),
}
REPLAY_ATOL = 2e-12
DEFAULT_INPUTS = Path("remote_work")


def load_record(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError(f"unexpected pinned receipt: {path}")
    record = json.loads(path.read_bytes())
    if record["graph_sha256"] != GRAPH_ID:
        raise ValueError(f"unexpected graph in {path}")
    return record


def read_inputs(root):
    parent = root / "flight_native_off_population_author_v_cuda_20261202"
    forward = root / "flight_native_off_vs_replay_20261202"
    parent_receipt = load_record(parent / "result.json", PARENT_SHA)
    forward_receipt = load_record(forward / "result.json", FORWARD_SHA)
    feedback = load_record(root / "flight_vs_lpi_feedback_20261202" / "result.json", FEEDBACK_SHA)
    if (parent_receipt["dt_ms"] != DT_MS or parent_receipt["author_vertical"] is not True
            or parent_receipt["engineering_pass"] is not True
            or feedback["parent_receipt_sha256"] != PARENT_SHA
            or feedback["parent_traces_sha256"] != parent_receipt["traces_sha256"]
            or feedback["parent_paths_sha256"] != parent_receipt["paths_sha256"]
            or forward_receipt["parent_result_sha256"] != PARENT_SHA
            or forward_receipt["parent_trace_sha256"] != parent_receipt["traces_sha256"]
            or forward_receipt["program_sha256"] != digest(Path(parent_model.__file__))):
        raise ValueError("inconsistent OFF input lineage")
    for folder, record, names in ((parent, parent_receipt, ("paths", "traces")),
                                  (forward, forward_receipt, ("traces",))):
        for name in names:
            suffix = "npz" if name == "traces" else "json"
            if digest(folder / f"{name}.{suffix}") != record[f"{name}_sha256"]:
                raise ValueError(f"{folder.name}/{name} differs from its receipt")

    mapped = json.loads((parent / "paths.json").read_bytes())
    paths = {"T5d_to_VS": mapped["T5d_to_VS"]}
    for key in (*FORWARD_ROUTES[1:], *LOCAL_ROUTES):
        paths[key] = [row[:3] for row in feedback["edge_rows"][key]]
    if sorted(paths["T5c_to_LPi34"]) != sorted(mapped["T5c_to_LPi"]):
        raise ValueError("the audited T5c route must match the original route")
    for key in ("T5d_to_VS", "T5c_to_LPi34", "LPi34_to_VS"):
        name = "T5c_to_LPi" if key == "T5c_to_LPi34" else key
        if [len(paths[key]), sum(row[2] for row in paths[key])] != forward_receipt["contacts"][name]:
            raise ValueError(f"{key} differs from the original replay")
    cells = {key: np.array([body for body, _ in feedback[f"{key}_bodies_and_side"]], dtype=np.int64)
             for key in ("LPi34", "LPi43")}
    cells["VS"] = np.array([feedback["VS_body"]], dtype=np.int64)
    return parent, forward, parent_receipt, forward_receipt, paths, cells


def first_active(values):
    rows = values != 0
    if rows.ndim == 2:
        rows = rows.any(axis=1)
    indices = np.flatnonzero(rows)
    return int(indices[0]) if indices.size else None


def indices(bodies, selected):
    result = np.searchsorted(bodies, selected)
    if np.any(result >= len(bodies)) or not np.array_equal(bodies[result], selected):
        raise ValueError("route runs outside the audited target population")
    return result


def embed(values, target_indices, size):
    result = np.zeros(values.shape[:-1] + (size,), dtype=np.float64)
    result[..., target_indices] = values
    return result


def fixed_routes(paths, cells, body_ids, voltage):
    """Compute exogenous conductances once; LaminaOrt conductance is independent of Vpost."""
    observed = {int(body): i for i, body in enumerate(body_ids)}
    padded = np.column_stack((voltage, np.full(len(voltage), REST_MV)))
    conductances, tonic, phases = {}, {}, {}
    for key in FORWARD_ROUTES:
        target = key.split("_to_")[1]
        route = owner(paths[key], ACH_REVERSAL_MV)
        source = padded[:, [observed.get(int(body), len(body_ids)) for body in route.source_indices]]
        target_indices = indices(cells[target], route.target_indices)
        trace = np.empty((len(voltage), len(target_indices)))
        vpost = np.full(len(target_indices), REST_MV)
        for tick, sample in enumerate(source):
            trace[tick] = route.conductance_rate_per_ms
            route.advance(tick, sample, vpost)
        route_tonic = route.baseline_conductance_rate_per_ms
        phases[key] = (first_active(source - REST_MV), first_active(trace - route_tonic))
        conductances[target] = embed(trace, target_indices, len(cells[target]))
        tonic[target] = embed(route_tonic, target_indices, len(cells[target]))
    return conductances, tonic, phases


def simulate(paths, cells, fixed, tonic_fixed, mode):
    """Integrate from common rest, then emit using that tick's integrated voltage."""
    active = (*MODES[mode], True)
    local_routes = [owner(paths[key], GLUCL_REVERSAL_MV) for key in LOCAL_ROUTES]
    source_keys, target_keys = zip(*(key.split("_to_") for key in LOCAL_ROUTES), strict=True)
    source_indices, target_indices, baselines = [], [], []
    for route, source, target in zip(local_routes, source_keys, target_keys, strict=True):
        source_indices.append(indices(cells[source], route.source_indices))
        target_indices.append(indices(cells[target], route.target_indices))
        baselines.append(route.baseline_conductance_rate_per_ms)
    tonic = [embed(baseline, target_index, len(cells[target]))
             for baseline, target_index, target in zip(baselines, target_indices, target_keys, strict=True)]
    state = {key: np.zeros(len(ids)) for key, ids in cells.items()}
    states = {key: np.empty_like(fixed[key]) for key in cells}
    n = len(fixed["VS"])
    local = np.zeros((n, len(LOCAL_ROUTES)))
    first_delivery = [None] * len(LOCAL_ROUTES)
    first_source = [None] * len(LOCAL_ROUTES)
    held_vs = np.empty(n)
    held_state = np.zeros(1)
    for tick in range(n):
        incoming = {}
        for i, (route, target) in enumerate(zip(local_routes, target_keys, strict=True)):
            g = route.conductance_rate_per_ms if active[i] else baselines[i]
            delta = g - baselines[i]
            local[tick, i] = np.sum(delta)
            if first_delivery[i] is None and np.any(delta != 0):
                first_delivery[i] = tick
            if mode != "no_reciprocal" or i == 2:
                loaded = embed(g, target_indices[i], len(cells[target])) if active[i] else tonic[i]
                incoming[target] = ((loaded, tonic[i], GLUCL_REVERSAL_MV),)
        for key in state:
            ach = (fixed[key][tick], tonic_fixed[key], ACH_REVERSAL_MV)
            state[key] = membrane(state[key], ach, *incoming.get(key, ()))
            states[key][tick] = state[key]
        held_state = membrane(held_state, (fixed["VS"][tick], tonic_fixed["VS"], ACH_REVERSAL_MV),
                              (tonic[2], tonic[2], GLUCL_REVERSAL_MV))
        held_vs[tick] = held_state[0]
        for i, (route, source, target) in enumerate(zip(local_routes, source_keys, target_keys, strict=True)):
            if active[i]:
                pre = REST_MV + state[source][source_indices[i]]
                if first_source[i] is None and np.any(pre != REST_MV):
                    first_source[i] = tick
                route.advance(tick, pre, REST_MV + state[target][target_indices[i]])
    phases = dict(zip(LOCAL_ROUTES, zip(first_source, first_delivery, strict=True), strict=True))
    return states, local, held_vs, phases, {
        key: {"contacts": sum(row[2] for row in paths[key]), "pairs": len(paths[key]),
              "source_bodies": len(route.source_indices), "target_bodies": len(route.target_indices),
              "tonic_range_rate_per_ms": [float(baseline.min()), float(baseline.max())],
              "mean_tonic_over_leak": float(baseline.mean() / LEAK)}
        for key, route, baseline in zip(LOCAL_ROUTES, local_routes, baselines, strict=True)
    }


def check_delay(phases):
    for key, (first_source, first_delivery) in phases.items():
        if first_delivery is not None and (first_source is None or first_delivery < first_source + DELAY_TICKS + 1):
            raise RuntimeError(f"{key} delivered before its delay: {first_source}, {first_delivery}")


def mean(values):
    return float(values[READOUT].mean())


def describe(states, held_vs):
    result = {f"{key}_mean_mv": mean(delta) for key, delta in states.items()}
    result.update({
        "VS_tonic_output_mean_mv": mean(held_vs),
        "LPi34_to_VS_mean_effect_mv": mean(states["VS"][:, 0] - held_vs),
    })
    for key in ("LPi34", "LPi43"):
        per_body = states[key][READOUT].mean(axis=0)
        result[f"{key}_positive_negative_counts"] = [
            int(np.sum(per_body > THRESHOLD_MV)), int(np.sum(per_body < -THRESHOLD_MV))]
    return result


def readout_checks(results):
    checks = {}
    for mode in MODES:
        up, down = results["up"][mode], results["down"][mode]
        checks[mode] = {
            "LPi34_up_depol": up["LPi34_mean_mv"] > THRESHOLD_MV,
            "LPi34_down_hyperpol": down["LPi34_mean_mv"] < -THRESHOLD_MV,
            "LPi43_down_depol": down["LPi43_mean_mv"] > THRESHOLD_MV,
            "LPi43_up_hyperpol": up["LPi43_mean_mv"] < -THRESHOLD_MV,
            "VS_down_depol": down["VS_mean_mv"] > THRESHOLD_MV,
            "VS_up_hyperpol": up["VS_mean_mv"] < -THRESHOLD_MV,
            "LPi34_inhibits_VS_during_up": up["LPi34_to_VS_mean_effect_mv"] < -THRESHOLD_MV,
        }
    up, down = (results[arm]["wt_reciprocal"] for arm in ("up", "down"))
    up_held, down_held = (results[arm]["lpi34_to_lpi43_tonic"] for arm in ("up", "down"))
    up_change = up_held["LPi43_mean_mv"] - up["LPi43_mean_mv"]
    down_change = down_held["LPi43_mean_mv"] - down["LPi43_mean_mv"]
    contrast = {
        "LPi43_held_minus_wt_up_mv": up_change,
        "LPi43_held_minus_wt_down_mv": down_change,
        "LPi43_up_hyperpolarization_selectively_attenuated": (
            up["LPi43_mean_mv"] < -THRESHOLD_MV and up_change > THRESHOLD_MV
            and abs(up_held["LPi43_mean_mv"]) < abs(up["LPi43_mean_mv"])
            and abs(up_change) > abs(down_change)
            and down["LPi43_mean_mv"] > THRESHOLD_MV and down_held["LPi43_mean_mv"] > THRESHOLD_MV
        ),
    }
    return checks, contrast


def run(root, output):
    started = perf_counter()
    parent, forward, record, prior_record, paths, cells = read_inputs(root)
    phase, results, differences = {}, {}, {}
    saved = cells.copy()
    with np.load(parent / "traces.npz", allow_pickle=False) as inputs, np.load(
            forward / "traces.npz", allow_pickle=False) as prior:
        ids, still = inputs["bodies"], inputs["still"]
        if (ids.shape != (986,) or len(np.unique(ids)) != len(ids)
                or still.shape != (10000, len(ids)) or not np.all(still == REST_MV)):
            raise ValueError("invalid pinned OFF observation layout or still input")
        # Starting at equilibrium, a constant signal stays there across the delay ring.
        quiet = still[:2 * DELAY_TICKS + 2]
        fixed, tonic, _ = fixed_routes(paths, cells, ids, quiet)
        for mode in MODES:
            states, conductance, held, _, routes = simulate(paths, cells, fixed, tonic, mode)
            if np.any(held) or np.any(conductance) or any(np.any(delta) for delta in states.values()):
                raise RuntimeError(f"{mode} changed spontaneous still-state voltage")

        for arm in ("up", "down"):
            voltage = inputs[arm]
            if voltage.shape != still.shape or not np.isfinite(voltage).all():
                raise ValueError(f"invalid pinned OFF {arm} voltage")
            fixed, tonic, forward_phase = fixed_routes(paths, cells, ids, voltage)
            check_delay(forward_phase)
            if any(first is not None and first < record["first_possible_effect_tick"]
                   for first, _ in forward_phase.values()):
                raise RuntimeError("T5 activity appeared before the archived physical delay")
            if not all(first is not None for _, first in forward_phase.values()):
                raise RuntimeError("at least one OFF input route has no distinguishing activity")
            direct = (fixed["VS"] - tonic["VS"])[:, 0]
            phase[arm], results[arm] = {"forward": forward_phase}, {}
            saved[f"{arm}_VS_ACh_delta_rate_per_ms"] = direct
            fixed_hold = None
            for mode in MODES:
                states, conductance, held, local_phase, route_metadata = simulate(paths, cells, fixed, tonic, mode)
                check_delay(local_phase)
                for ix, key in enumerate(LOCAL_ROUTES[:2]):
                    enabled = MODES[mode][ix]
                    if not enabled and np.any(conductance[:, ix]):
                        raise RuntimeError(f"{mode} unexpectedly modulates {key}")
                    if enabled and local_phase[key][1] is None:
                        raise RuntimeError(f"{mode} never distinguishes {key}")
                if local_phase["LPi34_to_VS"][1] is None:
                    raise RuntimeError(f"{mode} never distinguishes its LPi34 output")
                if fixed_hold is None:
                    fixed_hold = held
                elif not np.array_equal(fixed_hold, held):
                    raise RuntimeError("holding LPi34 output changed the direct VS pathway")
                phase[arm][mode] = local_phase
                results[arm][mode] = describe(states, held)
                if mode == "no_reciprocal":
                    old = np.column_stack((states["VS"][:, 0], direct, conductance[:, 2]))
                    old_held = np.column_stack((held, direct, np.zeros_like(held)))
                    differences[arm] = {
                        "intact": float(np.max(np.abs(old - prior[arm]))),
                        "lp34_output_tonic": float(np.max(np.abs(old_held - prior[f"{arm}_held"]))),
                    }
                    if max(differences[arm].values()) > REPLAY_ATOL:
                        raise RuntimeError(f"original forward replay diverged: {differences[arm]}")
                for key, delta in states.items():
                    saved[f"{arm}_{mode}_{key}_delta_mv"] = delta
                saved[f"{arm}_{mode}_LPi_delta_rate_per_ms"] = conductance
            saved[f"{arm}_VS_LPi34_output_tonic_delta_mv"] = fixed_hold

    signs, contrast = readout_checks(results)
    output.mkdir()
    trace_file = output / "traces.npz"
    np.savez_compressed(trace_file, **saved)
    result = {
        "schema": "mukha.vs-lpi-reciprocal-off.v1",
        "scope": "fixed archived right OFF somatic T5 voltages; local reciprocal LPi until VS 10112",
        "limits": ["unobserved T5 held at model rest", "no ON, LPi-to-T5 feedback or LPi43-to-VS route",
                   "LPi and VS are model voltages; kinetics, tonic load and gains are diagnostic inheritances",
                   "holding motion modulation preserves tonic load and is not a quantitative RNAi model"],
        "graph_sha256": GRAPH_ID, "program_sha256": digest(Path(__file__)),
        "parent_result_sha256": PARENT_SHA, "parent_trace_sha256": record["traces_sha256"],
        "parent_forward_receipt_sha256": FORWARD_SHA, "parent_forward_traces_sha256": prior_record["traces_sha256"],
        "feedback_anatomy_receipt_sha256": FEEDBACK_SHA,
        "dt_ms": DT_MS, "delay_ticks": DELAY_TICKS, "mean_window_ms": [200, 1000],
        "phase_fields": ["first_source_departure_tick", "first_conductance_departure_tick_before_integration"],
        "rest_mv": REST_MV, "ach_reversal_mv": ACH_REVERSAL_MV, "glu_cl_reversal_mv": GLUCL_REVERSAL_MV,
        "tonic_over_leak_per_route": TONIC_OVER_LEAK,
        "signed_effect_threshold_mv": THRESHOLD_MV,
        "baseline_reproduction_atol": REPLAY_ATOL, "baseline_max_abs_difference": differences,
        "local_traces_columns": LOCAL_ROUTES, "local_routes": route_metadata,
        "phase": phase, "results": results, "direction_checks": signs, "selective_hold_contrast": contrast,
        "engineering_pass": True,
        "frozen_off_signs_pass": all(signs["wt_reciprocal"].values()),
        "physiology_accepted": False,
        "traces_sha256": digest(trace_file), "elapsed_wall_s": perf_counter() - started,
    }
    result_json = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (output / "result.json").write_text(result_json, encoding="utf8")
    print(result_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)


if __name__ == "__main__":
    main()
