"""Measure the identified Tm-to-T5 excitation on the full local CUDA MaleCNS."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, DT_S
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .off_eye_inputs_check import FLOOR_MV
from .plant import GRAVITY
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .t5_cabin_grating_check import EXPOSURE_MS, exposures
from .t5_ct1_local import INPUT_SHA, PREFERRED, T5, metrics


PARENT_SHA = "93006838bb20d7ee2e22d53a51afac3363dbcacd0079a3935972ceb1c6305fec"
DIRECTIONS = ("up", "down")


def read_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"pinned digest differs for {path}")
    return raw


def same_bytes(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def run(args):
    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    parent = json.loads(read_bytes(args.parent / "result.json", PARENT_SHA))
    if parent["engineering_pass"] is not True or parent["graph_sha256"] != GRAPH_ID:
        raise ValueError("the previous Tm intervention did not pass on this graph")
    parent_traces = args.parent / "traces.npz"
    read_bytes(parent_traces, parent["traces_sha256"])
    anatomy = json.loads(read_bytes(args.slice, INPUT_SHA))
    bodies = tuple(sorted(map(int, parent["tm"])))
    source_ids = set(bodies)
    routes = [(pair["body"], int(target), pair["contacts"]) for target in T5
              for pair in anatomy["direct"][target] if pair["body"] in source_ids]
    for target in T5:
        contacts = sum(count for _, body, count in routes if body == int(target))
        if not contacts or contacts != parent["direct_tm_contact_coverage"][target]["native_upstream_contacts"]:
            raise ValueError(f"pinned Tm contact coverage differs for {target}")
    if tuple(parent["monitor_order"][-len(bodies):]) != bodies:
        raise ValueError("unexpected previous Tm monitor layout")

    camera = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                     right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    pose = camera.observe()
    images = {"up": exposures(pose, 0., 1), "down": exposures(pose, 0., -1)}
    up, down = (images[name] for name in DIRECTIONS)
    if len(up) != 50 or not np.array_equal(down, np.concatenate((up[:1], up[:0:-1]))):
        raise ValueError("the two physical stimuli must use the same images in opposite cyclic order")
    early_frames = parent["ticks_per_arm"] // parent["exposure_ticks"]
    image_digests = {name: [sha256(pair.tobytes()).hexdigest() for pair in frames]
                     for name, frames in images.items()}
    if any(image_digests[name][:early_frames] != parent["eye_pair_sha256"][name] for name in DIRECTIONS):
        raise ValueError("initial eye exposures differ from the pinned Tm experiment")
    hold = round(EXPOSURE_MS / (1000 * DT_S))
    if hold != parent["exposure_ticks"]:
        raise ValueError("the eye exposure interval differs from the Tm experiment")
    frames = {name: [EyeFrame(i * hold, *pair) for i, pair in enumerate(sequence)]
              for name, sequence in images.items()}
    frames["still"] = [frames["up"][0]] * len(up)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    adapted = AdaptedFlightVision(vision, frames["up"][0],
                                  baseline_scope="physical grating at phase 0, seated pose, pitch 18 deg")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    n_objects = len(ctx["ids"])
    n_edges = len(ctx["col"])
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=adapted, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                 additional_ort_projections=parent["l3_ort_projections"],
                                 tm2_projections=parent["medulla_projections"], t5_projections=routes)
    del ctx
    if circuit._cuda is None or "RTX 3070" not in torch.cuda.get_device_name():
        circuit.close()
        raise RuntimeError("this full-graph experiment requires the local RTX 3070 CUDA path")
    first_tm = len(MOTOR_BODIES)
    first_t5 = first_tm + len(bodies)
    delay = circuit.reference.delay
    early = parent["ticks_per_arm"]
    total = hold * len(up)
    split = hold + 3 * delay + 20
    traces = {}
    try:
        if (circuit.ort.config_sha256 != parent["ort_config_sha256"] or
                circuit.tm2.config_sha256 != parent["medulla_config_sha256"] or
                delay != parent["declared_delay_ticks"]):
            raise RuntimeError("the upstream conductance owners differ from the previous experiment")
        pilot = circuit.make_pilot(monitor_bodies=(*bodies, *map(int, T5)))
        origin = pilot.checkpoint()

        def observe(name, first, last):
            parts = []
            while first < last:
                exposure = first // hold
                stop = min(last, (exposure + 1) * hold)
                pilot.advance_held(first, frames[name][exposure], 25., stop - first, induction=False)
                parts.append(pilot.last_trace)
                first = stop
            return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

        prefix = observe("up", 0, split)
        midpoint = pilot.checkpoint()
        pending = {}
        changed_history = {}
        for key in ("ort", "tm2", "t5"):
            before = getattr(origin.circuit, key).history
            during = getattr(midpoint.circuit, key).history
            changed = during != before
            queued = np.arange(split - delay, split) % len(during)
            pending[key] = int(np.count_nonzero(changed[queued]))
            changed_history[key] = int(np.count_nonzero(changed))
        next_up = observe("up", split, early)
        pilot.restore(midpoint)
        rerun = observe("up", split, early)
        restored = all(same_bytes(next_up[key], rerun[key]) for key in next_up)
        traces["up_early"] = {key: np.concatenate((prefix[key], next_up[key])) for key in next_up}
        for name in DIRECTIONS:
            if name == "down":
                pilot.restore(origin)
                traces["down_early"] = observe(name, 0, early)
            pilot.restore(origin)
            circuit.set_t5_enabled(False)
            traces[f"{name}_cut"] = observe(name, 0, early)

        with np.load(parent_traces, allow_pickle=False) as pinned:
            upstream = {}
            for name in DIRECTIONS:
                live = traces[f"{name}_early"]["point_voltage"][:, first_tm:first_t5]
                cut = traces[f"{name}_cut"]["point_voltage"][:, first_tm:first_t5]
                previous = pinned[f"{name}_live_point_voltage"][:, -len(bodies):]
                upstream[name] = {"cut_equal": same_bytes(live, cut), "previous_equal": same_bytes(live, previous),
                                  "max_previous_difference_mv": float(np.max(np.abs(live - previous)))}
        delta = {name: (traces[f"{name}_early"]["point_voltage"][:, first_t5:] -
                        traces[f"{name}_cut"]["point_voltage"][:, first_t5:]) for name in DIRECTIONS}
        first_allowed = hold + 3 * delay + 2
        effects = {}
        for j, body in enumerate(T5):
            observed = np.maximum.reduce([np.abs(delta[name][:, j]) for name in DIRECTIONS])
            hits = np.flatnonzero(observed > FLOOR_MV)
            effects[body] = {"first_tick": int(hits[0]) if hits.size else None,
                             "peak_absolute_effect_mv": {name: float(np.max(np.abs(delta[name][:, j])))
                                                         for name in DIRECTIONS}}
        passed = (restored and all(pending.values()) and
                  all(row["previous_equal"] and row["cut_equal"] for row in upstream.values()) and
                  all(row["first_tick"] is not None and row["first_tick"] >= first_allowed
                      for row in effects.values()))
        print("Early full-graph excitation contract", passed, effects, upstream, pending, flush=True)
        if passed:
            for name in (*DIRECTIONS, "still"):
                pilot.restore(origin)
                traces[name] = observe(name, 0, total)
                print("Completed full period", name, flush=True)
        ids = list(circuit.t5_edges)
        config = circuit.t5.config_sha256
    finally:
        circuit.close()

    direction = {}
    if passed:
        still = traces["still"]["point_voltage"][:, first_t5:]
        for j, body in enumerate(T5):
            direction[body] = metrics({name: traces[name]["point_voltage"][:, first_t5 + j] - still[:, j]
                                       for name in DIRECTIONS}, PREFERRED[body], dt_ms=DT_S * 1000)
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = args.output / "traces.npz"
    np.savez_compressed(arrays, **{f"{name}_{key}": array for name, trace in traces.items()
                                  for key, array in trace.items()})
    result = {"schema": "mukha.t5-native-excitation.v1", "graph_sha256": GRAPH_ID,
              "graph_objects": n_objects, "graph_pairs": n_edges, "gpu": torch.cuda.get_device_name(),
              "parent_result_sha256": PARENT_SHA, "anatomy_sha256": INPUT_SHA, "t5_config_sha256": config,
              "t5_route": routes, "t5_edge_ids": ids, "eye_pair_sha256": image_digests,
              "dt_ms": DT_S * 1000, "induction": False, "exposure_ticks": hold,
              "window_ticks": total, "early_ticks": early, "earliest_causal_t5_tick": first_allowed,
              "monitor_order": [*MOTOR_BODIES, *bodies, *map(int, T5)],
              "upstream_voltage_identity": upstream, "effects": effects, "split_tick": split,
              "pending_history_entries": pending, "changed_history_entries": changed_history,
              "split_trace_bitwise": restored,
              "engineering_pass": bool(passed), "direction": direction,
              "biological_acceptance": False, "motor_spikes": {
                  name: int(trace["spikes"][:, :first_tm].sum()) for name, trace in traces.items()},
              "traces_sha256": sha256(arrays.read_bytes()).hexdigest()}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest", "receptor-table",
                "l1-edges", "l2-edges", "slice", "cuda-toolkit-bin", "parent", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    result = run(parser.parse_args())
    print(result["engineering_pass"], result["direction"])
    return 0 if result["engineering_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
