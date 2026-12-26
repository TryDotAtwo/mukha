"""Measure an identified Lai→L2 path after a bright step on the resident MaleCNS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .flight_vision import FlightVision
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit, _projection_pairs
from .resident_pilot import MOTOR_BODIES
from .tm2_flash_check import frame, join


R_LAI = ((88291, 61004, 24), (88858, 61004, 23), (113341, 61004, 14), (133305, 61004, 19))
R_L2 = ((88291, 25627, 35), (88858, 25627, 48), (113341, 25627, 61), (133305, 25627, 48))
LAI_L2 = ((61004, 25627, 23),)
RECEPTORS = tuple(row[0] for row in R_LAI)
READOUTS = RECEPTORS + (61004, 25627)
DT, ON, OFF, END, SPLIT = .1, 100, 2100, 4100, 145
FLOOR = 1e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(args):
    from male_cns_artificial_profile_20261122 import load_graph

    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    dark, light, after = frame(0, 0.), frame(ON, 1.), frame(OFF, 0.)
    projector = AdaptedFlightVision(vision, dark, baseline_scope="fixed dark lab exposure")
    active, drive = projector.project(light)
    if not set(RECEPTORS) <= set(ctx["ids"][active[drive > 0.]]) or np.isin(READOUTS[-2:], ctx["ids"][active]).any():
        raise ValueError("the eye must illuminate all four shared R1–R6 and only receptors")
    expected_direct = _projection_pairs(ctx, R_L2, set())[0]
    expected_lai = _projection_pairs(ctx, R_LAI, set())[0]
    # The second graded owner uses the same excitatory implementation previously used for Tm2.
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, tm2_projections=LAI_L2,
                                 additional_ort_projections=R_LAI,
                                 cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)
    if circuit.reference.dt != DT or np.any(circuit.reference.cutover.matrix.data[expected_direct] != 0.):
        circuit.close()
        raise ValueError("the pinned clock or the direct Ort owner differs")
    return circuit, (dark, light, after), {
        "readout_bodies": MOTOR_BODIES + READOUTS,
        "retina_to_l2_edges": expected_direct.tolist(), "retina_to_lai_edges": expected_lai.tolist(),
        "lai_to_l2_edges": circuit.tm2_edges, "projections": {"r_l2": R_L2, "r_lai": R_LAI, "lai_l2": LAI_L2},
        "projector": projector.metadata(), "ort_sha256": circuit.ort.config_sha256,
        "lai_output_sha256": circuit.tm2.config_sha256, "delay_ticks": circuit.reference.delay,
        "source_scope": "isolated candidate Lai→L2 with unchanged modeled retina input in the full graph",
    }


def recovery(value):
    dark = float(value[:ON].mean())
    pre = float(value[OFF - 1])
    depth = dark - pre
    if depth <= FLOOR:
        return {"pre_offset_depth_mv": depth, "time_to_one_over_e_ms": None}
    normalized = (dark - value[OFF - 1:]) / depth
    hit = np.flatnonzero(normalized <= np.exp(-1.))
    when = None
    if len(hit):
        k = int(hit[0])
        fraction = (normalized[k - 1] - np.exp(-1.)) / (normalized[k - 1] - normalized[k])
        when = ((k - 1) + fraction) * DT
    return {"pre_offset_depth_mv": depth, "time_to_one_over_e_ms": when}


def run(circuit, eyes):
    pilot = circuit.make_pilot(monitor_bodies=READOUTS)
    dark, light, after = eyes

    def observe(frame, start, stop):
        parts = []
        while start < stop:
            count = min(200, stop - start)
            pilot.advance_held(start, frame, 25., count, induction=False)
            parts.append(pilot.last_trace)
            start += count
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    pre = observe(dark, 0, ON)
    initial = pilot.checkpoint()
    results, snapshots = {}, {}
    for name, enabled in (("intact", True), ("cut", False)):
        pilot.restore(initial)
        circuit.set_tm2_enabled(enabled)
        early = observe(light, ON, SPLIT)
        snapshots[name] = pilot.checkpoint()
        late = observe(light, SPLIT, OFF)
        tail = observe(after, OFF, END)
        results[name] = join(join(pre, early), join(late, tail))
        if enabled:
            pilot.restore(snapshots[name])
            short = observe(light, SPLIT, SPLIT + 40)
            restored = all(values.tobytes() == late[key][:40].tobytes() for key, values in short.items())

    full, cut = (results[name]["point_voltage"] for name in ("intact", "cut"))
    equal_source = full[:, -6:-1].tobytes() == cut[:, -6:-1].tobytes()
    delta = full[:, -1] - cut[:, -1]
    hit = np.flatnonzero(np.abs(delta) > FLOOR)
    first = int(hit[0]) if len(hit) else None
    earliest = ON + 2 * circuit.reference.delay + 1
    before = snapshots["intact"].circuit
    start = initial.circuit
    pending = [int(np.count_nonzero(getattr(before, k).history != getattr(start, k).history))
               for k in ("ort", "tm2")]
    acute_and_restore_pass = bool(equal_source and restored and all(pending) and first is not None
                                  and first >= earliest and delta[first] < 0.)
    l2_spikes = {name: int(rows["spikes"][:, -1].sum()) for name, rows in results.items()}
    metrics = {name: recovery(rows["point_voltage"][:, -1]) for name, rows in results.items()}
    intact_time, cut_time = (metrics[name]["time_to_one_over_e_ms"] for name in ("intact", "cut"))
    return results, {"acute_and_restore_pass": acute_and_restore_pass, "earliest_l2_difference_tick": earliest,
                     "actual_l2_difference_tick": first, "sources_bitwise_equal": equal_source,
                     "first_l2_difference_mv": None if first is None else float(delta[first]),
                     "l2_spikes": l2_spikes,
                     "dark_baseline": [pre["point_voltage"][:, -2].mean(), pre["point_voltage"][:, -1].mean()],
                     "largest_intact_minus_cut_abs_mv": float(np.max(np.abs(delta))), "recovery": metrics,
                     "cut_slows_recovery": (cut_time > intact_time + DT
                                            if acute_and_restore_pass and not any(l2_spikes.values())
                                            and intact_time is not None and cut_time is not None else None),
                     "pending_history_at_split": pending, "restored_trace_bitwise_equal": restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges", "l2-edges", "cuda-toolkit-bin", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    circuit, eyes, meta = bind(args)
    try:
        if args.preflight:
            print(json.dumps(meta, allow_nan=False))
            return
        import torch

        gpu = torch.cuda.get_device_name()
        if circuit._cuda is None or "RTX 3070" not in gpu:
            raise RuntimeError("this experiment requires the local RTX 3070 CUDA owner")
        traces, values = run(circuit, eyes)
        args.output.mkdir(exist_ok=False)
        path = args.output / "traces.npz"
        np.savez_compressed(path, **{f"{case}_{key}": array for case, trace in traces.items() for key, array in trace.items()})
        from male_cns_artificial_profile_20261122 import GRAPH_ID

        result = {**meta, **values, "graph_sha256": GRAPH_ID, "graph_objects": len(circuit.body_ids),
                  "dt_ms": DT, "ticks_on_off_end_split": (ON, OFF, END, SPLIT), "gpu": gpu,
                  "program_sha256": digest(Path(__file__)), "trace_sha256": digest(path),
                  "induction": False, "biological_acceptance": False}
        (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(values, allow_nan=False))
        if not values["acute_and_restore_pass"]:
            raise RuntimeError(f"acute timing, source matching or restore differs; see {args.output / 'result.json'}")
    finally:
        circuit.close()


if __name__ == "__main__":
    main()
