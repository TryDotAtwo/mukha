"""Compare the graded L2 response to matched physical speed-gauge exposures."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from .flight_vision import FlightVision
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .tm2_flash_check import PROJECTIONS
from .vertical_speed_retinal_check import clamped_speed_frames


RECEPTORS = (168219, 178965, 208112, 212067, 221903, 245427)
L2 = (22775, 24124, 24137)
TICKS, SPLIT = 50, 12


def run(args):
    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    stationary, fall, rise = clamped_speed_frames(args.body, args.asset_manifest,
                                                [(speed, .25) for speed in (0., -1., 1.)])
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    adapted = AdaptedFlightVision(vision, stationary, baseline_scope="upright cabin, 0.25 m, zero vertical speed")
    # All arms use a single physical exposure at 3 s, held from neural tick 0.
    eyes = {"fall": replace(fall, tick=0), "rise": replace(rise, tick=0)}
    indices, low = adapted.project(eyes["fall"])
    _, high = adapted.project(eyes["rise"])
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx["ids"]
    if set(ids[indices[high != low]]) != set(RECEPTORS):
        raise ValueError("the matched exposure no longer reaches the declared receptor set")
    projections = PROJECTIONS if args.through_tm2 else ()
    tm2 = tuple(row[1] for row in projections)
    target_bodies = tm2 or L2
    observed = RECEPTORS + L2 + tm2
    ticks, split_tick = (100, 28) if tm2 else (TICKS, SPLIT)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=adapted, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                 tm2_projections=projections)
    del ctx
    traces = {}
    try:
        pilot = circuit.make_pilot(monitor_bodies=observed)
        start = pilot.checkpoint()
        set_gate = circuit.set_tm2_enabled if tm2 else circuit.set_ort_enabled

        def observe(frame, first, length):
            pilot.advance_held(first, frame, 25., length, induction=False)
            return pilot.last_trace

        for name, frame in eyes.items():
            for enabled in (True, False):
                pilot.restore(start)
                set_gate(enabled)
                traces[name, enabled] = observe(frame, 0, ticks)
        pilot.restore(start)
        prefix = observe(eyes["rise"], 0, split_tick)
        split = pilot.checkpoint()
        pending = np.count_nonzero(split.circuit.ort.history != start.circuit.ort.history)
        tm2_pending = (int(np.count_nonzero(split.circuit.tm2.history != start.circuit.tm2.history))
                       if tm2 else None)
        pilot.restore(split)
        suffix = observe(eyes["rise"], split_tick, ticks - split_tick)
        exact_restore = all(np.concatenate((prefix[key], suffix[key])).tobytes() ==
                            traces["rise", True][key].tobytes() for key in prefix)
        delay = circuit.reference.delay
        anatomy = circuit.anatomy
        ort_hash = circuit.ort.config_sha256
        tm2_hash = circuit.tm2.config_sha256 if tm2 else None
        dt = circuit.reference.dt
    finally:
        circuit.close()

    def voltages(key):
        return traces[key]["point_voltage"]

    def paired(enabled):
        return voltages(("rise", enabled)) - voltages(("fall", enabled))

    delta = (paired(True) - paired(False))[:, -len(target_bodies):]
    hits = [np.flatnonzero(np.abs(col) > 1e-10) for col in delta.T]
    first_difference = [int(ticks[0]) if len(ticks) else None for ticks in hits]
    receptor_slice = slice(len(MOTOR_BODIES), len(MOTOR_BODIES) + len(RECEPTORS))
    receptor_unchanged_by_cut = all(np.array_equal(voltages((name, True))[:, receptor_slice],
                                                   voltages((name, False))[:, receptor_slice]) for name in eyes)
    receptor_spikes = sum(int(row["spikes"][:, receptor_slice].sum()) for row in traces.values())
    if tm2:
        l2_slice = slice(receptor_slice.stop, receptor_slice.stop + len(L2))
        matched_l2 = all(np.array_equal(voltages((name, True))[:, l2_slice],
                                        voltages((name, False))[:, l2_slice]) for name in eyes)
        earliest = 2 * delay + 1
        transfer = (all(first is not None and first >= earliest for first in first_difference)
                    and np.all(delta[-1] < -1e-10) and matched_l2)
    else:
        transfer = first_difference == [delay] * len(L2) and np.all(delta[delay] < 0)
    transfer = transfer and receptor_unchanged_by_cut and receptor_spikes == 0
    args.output.mkdir(parents=True, exist_ok=False)
    trace_path = args.output / "lamina_traces.npz"
    route = "tm2" if tm2 else "ort"
    result_key = "ort_specific_l2" if not tm2 else "tm2_path_specific"
    np.savez_compressed(trace_path, **{f"{arm}_{route if enabled else 'cut'}_{field}": value
                                     for (arm, enabled), row in traces.items() for field, value in row.items()},
                       **{f"{result_key}_rise_minus_fall_mv" if tm2 else "ort_specific_rise_minus_fall_mv": delta})
    result = {"scope": f"Held physical speed-gauge exposures, acute full MaleCNS {route} conductance hypothesis",
              "graph_sha256": GRAPH_ID, "graph_objects": len(ids), "gpu": torch.cuda.get_device_name(),
              "projector": adapted.metadata(), "ort_config_sha256": ort_hash, "ort_anatomy": anatomy,
              "physical_exposure_tick": stationary.tick, "vertical_speeds_mps": [-1., 1.], "clearance_m": .25,
              "dt_ms": dt, "ticks_per_arm": ticks, "induction": False, "declared_delay_ticks": delay,
              "readout_body_ids": list(MOTOR_BODIES + observed),
              f"first_{result_key}_difference_tick": first_difference,
              f"{result_key}_difference_at_arrival_mv": delta[earliest if tm2 else delay].tolist(),
              f"{result_key}_difference_final_mv": delta[-1].tolist(),
              "matched_receptors_unchanged_by_cut": receptor_unchanged_by_cut,
              "receptor_spikes": receptor_spikes, "split_tick": split_tick, "pending_changes": int(pending),
              "split_restore_trace_bitwise": exact_restore, "graded_transfer_supported": bool(transfer),
              "engineering_pass": bool(transfer and pending and exact_restore and (not tm2 or tm2_pending)),
              "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest()}
    if tm2:
        result.update(tm2_projections=projections, tm2_config_sha256=tm2_hash,
                      earliest_causal_tm2_tick=earliest, matched_l2_with_cut=matched_l2,
                      split_pending_entries_tm2=tm2_pending)
    (args.output / "lamina_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "receptor-table", "l1-edges", "l2-edges", "cuda-toolkit-bin", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--through-tm2", action="store_true", help="Cut L2-to-Tm2 instead of the Ort route")
    result = run(parser.parse_args())
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["engineering_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
