"""Compare an enrolled R1–R6→L3 path on the full CUDA graph with a light step."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision, _pinned_bytes
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit, _projection_pairs
from .resident_pilot import MOTOR_BODIES


PARENT_SHA = "93006838bb20d7ee2e22d53a51afac3363dbcacd0079a3935972ceb1c6305fec"
TARGET_SHA = "7039bc5c5d75fcc5685febd0f878288c9c56601de8bb1dbd228f2d73730d138e"
DT_MS = .1
ON, OFF, END = 1000, 21100, 26100
CONTROL_TICKS = 40
WINDOW = 200
TOLERANCE_MV = 1e-10
OFF_KEY = "light_offset_1_to_0/"
# Yang et al. (2016) Table S1, HEK293A depolarizing step. Sensitivity only.
ASAP2F_DEPOLARIZATION = ((.81, 2.8), (.19, 135.))


def step_response(trace, transition):
    """Rows are observations at the end of successive model ticks."""
    pre = trace[transition - 1000:transition].mean(axis=0)
    return np.stack((trace[transition:transition + 1000].mean(axis=0) - pre,
                     trace[transition + 2000:transition + 5000].mean(axis=0) - pre))


def reporter_sensitivity(voltage):
    from scipy.signal import lfilter

    excursion = voltage - voltage[0]
    observed = np.zeros_like(voltage, dtype=np.float64)
    for fraction, tau_ms in ASAP2F_DEPOLARIZATION:
        attenuation = np.exp(-DT_MS / tau_ms)
        observed += fraction * lfilter([1. - attenuation], [1., -attenuation], excursion, axis=0)
    return observed


def experimental_ranges(measured):
    """Use fixed, joint per-animal resampling of early and late for each alignment."""
    output = {}
    for alignment in ("midpoint", "last_old_frame", "first_new_frame"):
        row = measured["contrasts"][OFF_KEY + alignment]
        voltage_positive = -np.asarray(list(row["native_dF_F0_by_fly"].values()), dtype=np.float64)
        if voltage_positive.shape != (15, 2) or not np.isfinite(voltage_positive).all():
            raise ValueError("the frozen ASAP2f offset table has changed")
        group = voltage_positive.mean(axis=0)
        indices = np.random.default_rng(0).integers(0, len(voltage_positive), (20_000, len(voltage_positive)))
        samples = voltage_positive[indices].mean(axis=1)
        if np.any(samples[:, 0] <= 0):
            raise ValueError("the early effect cannot normalize this bootstrap sample")
        output[alignment] = {
            "early_voltage_positive_fraction": float(group[0]),
            "late_voltage_positive_fraction": float(group[1]),
            "late_over_early": float(group[1] / group[0]),
            "bootstrap_95pct": np.quantile(samples[:, 1] / samples[:, 0], (.025, .975)).tolist(),
        }
    return output


def prepare(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    parent = json.loads(_pinned_bytes(args.parent, PARENT_SHA))
    target = json.loads(_pinned_bytes(args.asap, TARGET_SHA))
    if parent["graph_sha256"] != GRAPH_ID or parent["dt_ms"] != DT_MS or not parent["engineering_pass"]:
        raise ValueError("wrong parent for the L3 paths")
    projections = [tuple(row) for row in parent["l3_ort_projections"]]
    receptors = tuple(sorted({row[0] for row in projections}))
    l3 = tuple(sorted({row[1] for row in projections}))
    if (len(projections), sum(row[2] for row in projections), len(l3)) != (61, 325, 13):
        raise ValueError("the L3 contact inventory differs")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    _projection_pairs(ctx, projections, set(ctx["pairs"]["edge_ids"]))
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    dark_rgb = np.zeros(vision.image_shape, dtype=np.float32)
    lit_rgb = np.ones_like(dark_rgb)
    for image in (dark_rgb, lit_rgb):
        image.setflags(write=False)
    dark, lit = EyeFrame(0, dark_rgb, dark_rgb), EyeFrame(ON, lit_rgb, lit_rgb)
    projector = AdaptedFlightVision(vision, dark, baseline_scope="fixed dark lab exposure")
    dark_indices, dark_drive = projector.project(dark)
    lit_indices, lit_drive = projector.project(lit)
    if (not np.array_equal(dark_indices, lit_indices) or np.any(dark_drive)
            or not np.all(lit_drive > 0)
            or not set(receptors) <= set(ctx["ids"][lit_indices])
            or np.isin(l3, ctx["ids"][lit_indices]).any()):
        raise ValueError("the step must drive only the existing receptor input")
    dark_after = EyeFrame(OFF, dark_rgb, dark_rgb)
    metadata = {
        "graph_sha256": GRAPH_ID, "graph_objects": len(ctx["ids"]),
        "parent_sha256": PARENT_SHA, "asap_sha256": TARGET_SHA,
        "program_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "dt_ms": DT_MS, "induction": False, "light_on_tick": ON, "light_off_tick": OFF,
        "end_tick": END, "eye_shape": vision.image_shape,
        "rgb_levels": [0, 1], "exposure_sha256": [sha256(x.tobytes()).hexdigest() for x in (dark_rgb, lit_rgb)],
        "projector": projector.metadata(), "illuminated_r1_r6_count": len(lit_indices),
        "lit_drive_range_mv_per_tick": [float(lit_drive.min()), float(lit_drive.max())],
        "readout_bodies": list(MOTOR_BODIES + receptors + l3),
        "l3_r1_r6_projections": projections,
        "offset_late_over_early_data": experimental_ranges(target),
    }
    return ctx, projections, receptors, l3, projector, (dark, lit, dark_after), metadata


def bind_circuit(args, prepared, cuda_toolkit_bin):
    ctx, pairs, receptors, l3, projector, frames, meta = prepared
    return ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                              projector=projector, cuda_toolkit_bin=cuda_toolkit_bin,
                              additional_ort_projections=pairs)


def run(args, prepared):
    import torch

    _, _, receptors, l3, _, frames, meta = prepared
    circuit = bind_circuit(args, prepared, args.cuda_toolkit_bin)
    if circuit._cuda is None or "RTX 3070" not in torch.cuda.get_device_name():
        circuit.close()
        raise RuntimeError("this full-graph assay requires the local RTX 3070 CUDA runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    receptor_columns = slice(len(MOTOR_BODIES), len(MOTOR_BODIES) + len(receptors))
    l3_columns = slice(receptor_columns.stop, None)
    traces = []
    started = perf_counter()

    def observe(first, last, image):
        parts = []
        while first < last:
            length = min(WINDOW, last - first)
            pilot.advance_held(first, image, 25., length, induction=False)
            parts.append(pilot.last_trace)
            first += length
        return {field: np.concatenate([part[field] for part in parts]) for field in parts[0]}

    def status(phase):
        print(f"{phase}, tick {circuit.tick}, {perf_counter() - started:.1f} wall seconds", flush=True)

    try:
        pilot = circuit.make_pilot(monitor_bodies=receptors + l3)
        status("ready on RTX 3070")
        traces.append(observe(0, ON, frames[0]))
        baseline = pilot.checkpoint()
        short = observe(ON, ON + CONTROL_TICKS, frames[1])
        pilot.restore(baseline)
        circuit.set_ort_enabled(False)
        cut = observe(ON, ON + CONTROL_TICKS, frames[1])
        delay = circuit.reference.delay
        l3_delta = short["point_voltage"][:, l3_columns] - cut["point_voltage"][:, l3_columns]
        receptors_through_arrival = np.array_equal(short["point_voltage"][:delay + 1, receptor_columns],
                                                  cut["point_voltage"][:delay + 1, receptor_columns])
        passed = (np.all(np.abs(l3_delta[:delay]) <= TOLERANCE_MV)
                  and np.all(l3_delta[delay] < -TOLERANCE_MV) and receptors_through_arrival)
        meta.update({
            "gpu": torch.cuda.get_device_name(), "ort_config_sha256": circuit.ort.config_sha256,
            "ort_delay_ticks": delay, "acute_control_pass": bool(passed),
            "acute_receptors_equal_through_arrival": receptors_through_arrival,
            "acute_l3_live_minus_cut_at_arrival_mv": l3_delta[delay].tolist(),
        })
        if not passed:
            np.savez_compressed(args.output / "acute.npz", **{
                f"{name}_{key}": value for name, trace in (("live", short), ("cut", cut))
                for key, value in trace.items()})
            (args.output / "result.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
            raise RuntimeError("acute Ort control failed before continuing the light step")
        pilot.restore(baseline)
        continuous = observe(ON, ON + CONTROL_TICKS, frames[1])
        if not all(np.array_equal(continuous[name], short[name]) for name in short):
            raise RuntimeError("continuing from the baseline changed the acute intact response")
        status("acute Ort control and restore passed")
        traces.append(continuous)
        bright_tick = ON + CONTROL_TICKS
        while bright_tick < OFF:
            next_tick = min(OFF, bright_tick + 5000)
            traces.append(observe(bright_tick, next_tick, frames[1]))
            bright_tick = next_tick
            status("bright plateau")
        traces.append(observe(OFF, END, frames[2]))
        status("dark response")
    finally:
        circuit.close()

    trace = {key: np.concatenate([part[key] for part in traces]) for key in traces[0]}
    l3_mv = trace["point_voltage"][:, l3_columns]
    onset, offset = (step_response(l3_mv, boundary) for boundary in (ON, OFF))
    observed_offset = step_response(reporter_sensitivity(l3_mv), OFF)
    comparisons = {}
    for observer, response in (("instantaneous_linear", offset), ("hek293a_depolarization_sensitivity", observed_offset)):
        early, late = response.mean(axis=1)
        ratio = float(late / early) if early > TOLERANCE_MV else None
        comparisons[observer] = {
            "mean_early_late_in_mv_equivalent": [float(early), float(late)],
            "late_over_early": ratio,
            "inside_experimental_intervals": {
                name: bool(ratio is not None and bounds["bootstrap_95pct"][0] <= ratio <= bounds["bootstrap_95pct"][1])
                for name, bounds in meta["offset_late_over_early_data"].items()
            },
        }
    trace_path = args.output / "traces.npz"
    np.savez_compressed(trace_path, **trace)
    result = {
        **meta, "scope": "uniform RGB proxy, candidate L3 point voltage, full CUDA graph",
        "probe_windows_ms_pre_early_late": [[-100, 0], [0, 100], [200, 500]],
        "l3_onset_mv_early_late_by_cell": onset.tolist(),
        "l3_offset_mv_early_late_by_cell": offset.tolist(),
        "offset_observer_comparisons": comparisons,
        "asap2f_sensitivity_fraction_tau_ms": ASAP2F_DEPOLARIZATION,
        "r1_r6_monitored_spikes": int(trace["spikes"][:, receptor_columns].sum()),
        "l3_monitored_spikes": int(trace["spikes"][:, l3_columns].sum()),
        "l3_bright_prestep_drift_mv_by_cell": (l3_mv[OFF - 1] - l3_mv[OFF - 1000]).tolist(),
        "trace_sha256": sha256(trace_path.read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started,
        "biological_acceptance": False,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges", "l2-edges",
                "parent", "asap", "cuda-toolkit-bin", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true", help="verify source graph, light drive and observer inputs")
    args = parser.parse_args()
    prepared = prepare(args)
    if args.preflight:
        circuit = bind_circuit(args, prepared, None)
        try:
            report = {key: prepared[-1][key] for key in (
                "graph_objects", "illuminated_r1_r6_count", "lit_drive_range_mv_per_tick",
                "offset_late_over_early_data")}
            report.update(ort_delay_ticks=circuit.reference.delay, ort_config_sha256=circuit.ort.config_sha256)
            print(json.dumps(report, allow_nan=False))
        finally:
            circuit.close()
    else:
        run(args, prepared)


if __name__ == "__main__":
    main()
