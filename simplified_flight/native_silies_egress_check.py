"""Short full-MaleCNS CUDA check of the two complete Silies egress cuts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .lamina_lai_release_control import collect, exact
from .native_l3_l4_cut_check import resolve, variation
from .native_l2_flash_check import DT_MS, FLASH_TICKS, FLOOR_MV, MOTOR_BODIES, ResidentOrtCircuit, digest
from .silies_l4_egress import resolve_egress


ARMS = ("intact", "R1-R6", "L2")
SPLIT = 40
REPLAY_END = 80


def bind_branch(args, ctx, data, masks, arm, toolkit):
    projector, _, paths, _, l3_edges, _, _, _ = data
    tm_routes = paths["lamina_to_tm"] + paths["tm_to_t5"]
    edges = np.empty(0, dtype=np.intp)
    if arm == "R1-R6":
        edges = masks[arm]["point"]
    if arm == "L2":
        edges = masks[arm]["all"]
        blocked_bodies = set(ctx["ids"][ctx["col"][masks[arm]["tm_t5"]]])
        tm_routes = [pair for pair in tm_routes if pair[0] not in blocked_bodies]
        if len(tm_routes) != len(paths["lamina_to_tm"]) + len(paths["tm_to_t5"]) - len(masks[arm]["tm_t5"]):
            raise ValueError("wrong filtered graded owner size")
    weight = ctx["weight"]
    old = weight[edges].copy()
    weight[edges] = 0.
    try:
        circuit = ResidentOrtCircuit(
            ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
            projector=projector, ort_enabled=arm != "R1-R6", cuda_toolkit_bin=toolkit,
            additional_ort_projections=paths["retina_to_l3"],
            tm2_projections=[(a, b, c) for a, b, _, c in l3_edges],
            t5_projections=tm_routes,
        )
    finally:
        weight[edges] = old
    try:
        circuit_edges = circuit.reference.cutover.matrix.data
        if (circuit.reference.dt != DT_MS or circuit.ort_enabled != (arm != "R1-R6")
                or circuit.tm2_edges != tuple(row[2] for row in l3_edges)
                or np.any(circuit_edges[edges] != 0.)
                or len(circuit.t5_edges) != len(tm_routes)
                or (arm == "L2" and np.intersect1d(circuit.t5_edges, masks[arm]["tm_t5"]).size)):
            raise ValueError(f"{arm}: wrong clock, release gate or route partition")
    except Exception:
        circuit.close()
        raise
    return circuit


def observe_branch(circuit, gray, light, monitors):
    pilot = circuit.make_pilot(monitor_bodies=monitors)
    initial = pilot.checkpoint()
    gray_trace = collect(pilot, gray, 0, REPLAY_END)
    pilot.restore(initial)
    head = collect(pilot, light, 0, SPLIT)
    split = pilot.checkpoint()
    tail = collect(pilot, light, SPLIT, FLASH_TICKS)
    pilot.restore(split)
    replay = collect(pilot, light, SPLIT, REPLAY_END)
    restored = {key: exact(replay[key], tail[key][:REPLAY_END - SPLIT]) for key in tail}
    trace = {key: np.concatenate((head[key], tail[key])) for key in head}
    return trace, gray_trace, restored


def monitors_for(data, ctx, masks):
    _, _, paths, (sources, targets), _, _, anchors, _ = data
    source_body = ctx["ids"][ctx["col"][masks["R1-R6"]["all"]]]
    r1_r6 = sorted(set(anchors) & set(source_body))
    source_body = ctx["ids"][ctx["col"][masks["L2"]["all"]]]
    l2_bodies = set(source_body)
    l2 = sorted(set(anchors) & l2_bodies)
    affected = {b for a, b, _ in paths["lamina_to_tm"] if a in l2_bodies}
    retained = {b for a, b, _ in paths["lamina_to_tm"] if a not in l2_bodies}
    if affected & retained:
        raise ValueError("expected disjoint L2-only and L3-only graded Tm witnesses")
    groups = {"r1_r6": r1_r6, "l2": l2, "l3": sources, "l4": targets,
              "tm_l2": sorted(affected), "tm_other": sorted(retained)}
    monitors = tuple(body for group in groups.values() for body in group)
    if not all(groups.values()) or len(set(monitors + MOTOR_BODIES)) != len(monitors) + len(MOTOR_BODIES):
        raise ValueError("empty or overlapping Silies readout group")
    return groups, monitors


def summarize(groups, traces, gray_traces, restored, delay):
    first = len(MOTOR_BODIES)
    differences = {}
    flash = {}
    for group, bodies in groups.items():
        cols = slice(first, first + len(bodies))
        flash[group] = {arm: traces[arm]["point_voltage"][:, cols]
                        - gray_traces[arm]["point_voltage"][0, cols] for arm in ARMS}
        differences[group] = {arm: variation(flash[group][arm] - flash[group]["intact"], FLOOR_MV)
                              for arm in ARMS[1:]}
        first += len(bodies)
    count = {group: {arm: variation(wave, FLOOR_MV) for arm, wave in waves.items()}
             for group, waves in flash.items()}
    validate = {
        "nonzero_intact_all_groups": all(item["intact"]["bodies"] > 0 for item in count.values()),
        "gray_stays_at_rest": all(np.abs(row["point_voltage"] - row["point_voltage"][:1]).max() <= FLOOR_MV
                                  for row in gray_traces.values()),
        "r_cut_preserves_retinal_response": exact(flash["r1_r6"]["intact"], flash["r1_r6"]["R1-R6"]),
        "r_cut_removes_l2_l3_l4_and_tm_responses": all(
            count[group]["R1-R6"]["bodies"] == 0 for group in ("l2", "l3", "l4", "tm_l2", "tm_other")
        ),
        "l2_cut_preserves_retina_l2_l3_l4_and_other_tm": all(
            differences[group]["L2"]["bodies"] == 0 for group in ("r1_r6", "l2", "l3", "l4", "tm_other")
        ),
        "l2_cut_removes_its_tm_drive_after_delay": (
            count["tm_l2"]["L2"]["bodies"] == 0
            and differences["tm_l2"]["L2"]["first_tick_zero_based"] is not None
            and differences["tm_l2"]["L2"]["first_tick_zero_based"] >= 2 * delay + 1
        ),
        "restore_bitwise": all(all(values.values()) for values in restored.values()),
    }
    return {"engineering_pass": all(validate.values()), "checks": validate,
            "voltage_responses": count, "voltage_differences_to_intact": differences,
            "monitored_spike_counts": {arm: int(traces[arm]["spikes"].sum()) for arm in ARMS},
            "restore": restored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges", "l2-edges",
                 "cuda-toolkit-bin", "parent", "flash-parent", "audit", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    args.graph_id = GRAPH_ID
    data = resolve(args)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    masks, census = resolve_egress(args, ctx, data[2], data[4])
    groups, monitors = monitors_for(data, ctx, masks)
    if args.preflight:
        # Resolve route ownership through the actual constructor before a GPU job.
        for arm in ARMS:
            circuit = bind_branch(args, ctx, data, masks, arm, None)
            try:
                circuit.make_pilot(monitor_bodies=monitors)
            finally:
                circuit.close()
        print(json.dumps({"preflight": True, "graph_objects": len(ctx["ids"]),
                          "cut_pair_counts": {arm: len(mask["all"]) for arm, mask in masks.items()},
                          "monitors": {group: len(bodies) for group, bodies in groups.items()}}))
        return

    import torch

    gpu = torch.cuda.get_device_name()
    if "RTX 3070" not in gpu:
        raise RuntimeError("this check requires the local RTX 3070")
    args.output.mkdir(exist_ok=False)
    gray, _, light = data[1]
    traces, gray_traces, replay, seconds = {}, {}, {}, {}
    for arm in ARMS:
        start = perf_counter()
        circuit = bind_branch(args, ctx, data, masks, arm, args.cuda_toolkit_bin)
        try:
            if circuit._cuda is None:
                raise RuntimeError("unexpected CPU fallback")
            delay = circuit.reference.delay
            traces[arm], gray_traces[arm], replay[arm] = observe_branch(circuit, gray, light, monitors)
        finally:
            circuit.close()
        seconds[arm] = perf_counter() - start
        print(f"Completed {arm} in {seconds[arm]:.2f}s", flush=True)
    checks = summarize(groups, traces, gray_traces, replay, delay)
    trace_path = args.output / "traces.npz"
    np.savez_compressed(trace_path, bodies=np.asarray(MOTOR_BODIES + monitors, dtype=np.int64),
                        **{f"{arm}_{stimulus}_{key}": values
                           for stimulus, arms in (("light", traces), ("gray", gray_traces))
                           for arm, row in arms.items() for key, values in row.items()})
    report = {
        "schema": "mukha.silies-whole-type-egress.v1",
        "scope": "Numerical 20-ms light pulse and complete type-specific output cuts; no calcium observer.",
        "physiological_acceptance": False,
        "graph_sha256": GRAPH_ID, "graph_objects": len(ctx["ids"]), "graph_pairs": len(ctx["col"]),
        "gpu": gpu, "dt_ms": DT_MS, "ticks": FLASH_TICKS, "replay": [SPLIT, REPLAY_END],
        "delay_ticks": delay, "induction": False, "seconds_by_arm_including_setup": seconds,
        "projector": data[0].metadata(), "monitors": groups, "owner_census": census,
        "runner_sha256": digest(Path(__file__)),
        "resolver_sha256": digest(Path(__file__).with_name("silies_l4_egress.py")),
        "traces_sha256": digest(trace_path), **checks,
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    if not report["engineering_pass"]:
        raise RuntimeError("whole-type egress checks failed; see saved traces and verdict")


if __name__ == "__main__":
    main()
