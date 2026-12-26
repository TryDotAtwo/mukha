"""Hold Lai release at its dark equilibrium while preserving conductance to L2."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lamina_lai_recovery_check import DT, END, FLOOR, OFF, ON, READOUTS, SPLIT, bind, digest, join, recovery


def collect(pilot, eyes, start, stop):
    samples = []
    for tick in range(start, stop, 200):
        pilot.advance_held(tick, eyes, 25., min(200, stop - tick), induction=False)
        samples.append(pilot.last_trace)
    return {key: np.concatenate([sample[key] for sample in samples]) for key in samples[0]}


def exact(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def run(circuit, eyes, parent_trace):
    pilot = circuit.make_pilot(monitor_bodies=READOUTS)
    dark, light, after = eyes
    prefix = collect(pilot, dark, 0, ON)
    start = pilot.checkpoint()
    initial_chemistry = start.circuit.tm2
    steady = initial_chemistry.release, initial_chemistry.history, initial_chemistry.conductance
    results = {}
    for arm in ("intact", "held"):
        pilot.restore(start)
        circuit.hold_tm2_release_at_rest(arm == "held")
        early = collect(pilot, light, ON, SPLIT)
        if arm == "held":
            split = pilot.checkpoint()
        late = collect(pilot, light, SPLIT, OFF)
        tail = collect(pilot, after, OFF, END)
        results[arm] = join(join(prefix, early), join(late, tail))

    end_chemistry = pilot.checkpoint().circuit.tm2
    full, held = (results[arm]["point_voltage"] for arm in ("intact", "held"))
    delta = full[:, -1] - held[:, -1]
    earliest = ON + 2 * circuit.reference.delay + 1
    differing = np.flatnonzero(np.abs(delta) > FLOOR)
    actual = int(differing[0]) if len(differing) else None
    circuit.hold_tm2_release_at_rest(False)
    pilot.restore(split)
    resumed = collect(pilot, light, SPLIT, SPLIT + 40)
    history_changed = int(np.count_nonzero(split.circuit.ort.history != start.circuit.ort.history))
    checks = {
        "intact_equals_archive": all(exact(value, parent_trace[f"intact_{key}"])
                                     for key, value in results["intact"].items()),
        "chemistry_at_dark_equilibrium": all(exact(reference, value) for reference, value in zip(
            steady, (end_chemistry.release, end_chemistry.history, end_chemistry.conductance))),
        "upstream_voltages_equal": exact(full[:, -6:-1], held[:, -6:-1]),
        "l2_exact_before_release_arrival": exact(full[:earliest, -1], held[:earliest, -1]),
        "phasic_lai_lowers_l2_at_flash_end": bool(delta[OFF - 1] < -FLOOR),
        "subthreshold_l2": not any(row["spikes"][:, -1].any() for row in results.values()),
        "held_restore_exact": history_changed > 0 and all(exact(value, results["held"][key][SPLIT:SPLIT + 40])
                                                         for key, value in resumed.items()),
    }
    metrics = {arm: recovery(row["point_voltage"][:, -1]) for arm, row in results.items()}
    normal, frozen = (metrics[key]["time_to_one_over_e_ms"] for key in ("intact", "held"))
    return results, {
        "engineering_pass": all(checks.values()), "checks": checks, "recovery": metrics,
        "first_difference_tick": actual, "earliest_release_arrival": earliest,
        "difference_at_flash_end_mv": float(delta[OFF - 1]), "recovery_held_minus_intact_ms": (
            frozen - normal if all(checks.values()) and normal is not None and frozen is not None else None),
        "ort_history_entries_changed_at_split": history_changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges",
                "l2-edges", "cuda-toolkit-bin", "parent", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    parent = json.loads((args.parent / "result.json").read_text(encoding="utf-8"))
    archive = args.parent / "traces.npz"
    if digest(archive) != parent["trace_sha256"]:
        raise ValueError("the archived Lai comparison bytes differ")
    circuit, eyes, meta = bind(args)
    try:
        from male_cns_artificial_profile_20261122 import GRAPH_ID

        if (parent["graph_sha256"] != GRAPH_ID or list(meta["readout_bodies"]) != parent["readout_bodies"]
                or parent["ticks_on_off_end_split"] != [ON, OFF, END, SPLIT]
                or any(meta[key] != parent[key] for key in ("ort_sha256", "lai_output_sha256", "projector"))
                or parent["dt_ms"] != DT):
            raise ValueError("the Lai diagnosis does not match the archived run")
        if args.preflight:
            print(json.dumps(meta, allow_nan=False))
            return 0
        import torch

        gpu = torch.cuda.get_device_name()
        if circuit._cuda is None or "RTX 3070" not in gpu:
            raise RuntimeError("this experiment requires the local RTX 3070 CUDA owner")
        with np.load(archive, allow_pickle=False) as previous:
            traces, result = run(circuit, eyes, previous)
        args.output.mkdir(exist_ok=False)
        trace_path = args.output / "traces.npz"
        np.savez_compressed(trace_path, **{f"{arm}_{key}": value for arm, row in traces.items()
                                          for key, value in row.items()})
        sources = ("lamina_lai_release_control.py", "lamina_lai_recovery_check.py", "resident_ort_pilot.py",
                   "lamina_ort_cuda.py", "lamina_ort_cuda.cu")
        report = {**meta, **result, "graph_sha256": GRAPH_ID, "graph_objects": len(circuit.body_ids), "gpu": gpu,
                  "dt_ms": DT, "ticks_on_off_end_split": (ON, OFF, END, SPLIT),
                  "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in sources},
                  "parent_receipt_sha256": digest(args.parent / "result.json"), "trace_sha256": digest(trace_path),
                  "induction": False, "biological_acceptance": False}
        (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
        print(json.dumps(result, allow_nan=False))
        return 0 if result["engineering_pass"] else 1
    finally:
        circuit.close()


if __name__ == "__main__":
    raise SystemExit(main())
