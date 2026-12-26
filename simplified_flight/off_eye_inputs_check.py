"""Measure native lamina-to-Tm inputs for the CT1/T5 candidate on CUDA."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, DT_S
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .plant import GRAVITY
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .t5_cabin_grating_check import EXPOSURE_MS, exposures
from .t5_ct1_local import INPUT_SHA
from .vs_visual_population import Anatomy, RELAY_TO_LAMINA


FRAMES = 4
FLOOR_MV = 1e-10
CROSS_COLUMN_TM9 = 92079
CROSS_COLUMN_INPUTS = ((71978, CROSS_COLUMN_TM9, 2, 14743084),
                       (76571, CROSS_COLUMN_TM9, 1, 14743087))
CROSS_COLUMN_ORT = ((181326, 71978, 1), (294916, 71978, 1),
                    (282491, 76571, 3), (285516, 76571, 2))


def select_paths(anatomy, sources, l2_pairs):
    """Select same-column paths ending on the fixed direct/CT1 Tm roster."""
    receptors = set()
    histamine, medulla = set(), set()
    enrolled = {}
    for key, source in sources.items():
        tm = int(key)
        column = anatomy.hexes[tm]
        family = RELAY_TO_LAMINA["T5"][source["family"]]
        if source["ray_deg"] is None or column != ("R", *source["hex"]):
            continue
        for lamina, _, tm_contacts in anatomy.typed(anatomy.inputs(tm), family):
            if anatomy.hexes[lamina] != column:
                continue
            upstream = [(body, lamina, contacts) for body, _, contacts in anatomy.inputs(lamina)
                        if anatomy.receptors.get(body) == column and
                        (family == "L3" or (body, lamina, contacts) in l2_pairs)]
            if upstream:
                receptors.update(body for body, _, _ in upstream)
                if family == "L3":
                    histamine.update(upstream)
                medulla.add((lamina, tm, tm_contacts))
                enrolled.setdefault(tm, {"family": source["family"], "hex": list(column[1:]),
                                         "lamina_family": family, "lamina": []})["lamina"].append(lamina)
    return sorted(receptors), sorted(histamine), sorted(medulla), enrolled


def run(args):
    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    raw = args.slice.read_bytes()
    if sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError("wrong local CT1/T5 anatomy")
    data = json.loads(raw)
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    with args.l2_edges.open(encoding="utf-8", newline="") as table:
        l2_pairs = {tuple(int(row[key]) for key in ("r16_body_id", "l2_body_id", "synapse_contacts"))
                    for row in csv.DictReader(table)}
    receptors, histamine, medulla, enrolled = select_paths(anatomy, data["sources"], l2_pairs)
    if args.cross_column_tm9:
        if CROSS_COLUMN_TM9 in enrolled or not set(CROSS_COLUMN_ORT).issubset(histamine):
            raise ValueError("the cross-column arm requires only two previously unused L3 outputs")
        for pair in CROSS_COLUMN_INPUTS:
            anatomy.verify_pair(pair)
            if (anatomy.kind[pair[0]] != "L3" or anatomy.side[pair[0]] != "R" or
                    anatomy.hexes[pair[0]] == anatomy.hexes[CROSS_COLUMN_TM9]):
                raise ValueError("the expected neighboring right L3 is absent")
            medulla.append(pair[:3])
        if anatomy.kind[CROSS_COLUMN_TM9] != "Tm9" or anatomy.side[CROSS_COLUMN_TM9] != "R":
            raise ValueError("unexpected Tm9 target")
        enrolled[CROSS_COLUMN_TM9] = {"family": "Tm9", "hex": list(anatomy.hexes[CROSS_COLUMN_TM9][1:]),
                                      "lamina_family": "L3", "lamina": [p[0] for p in CROSS_COLUMN_INPUTS]}
    lamina = sorted({pre for pre, _, _ in medulla})
    tm = sorted(enrolled)
    if set(anatomy.kind[body] for body in tm) != set(RELAY_TO_LAMINA["T5"]) or not histamine:
        raise ValueError("no independently observable path for one or more Tm input types")
    del anatomy

    camera = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                     right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    pose = camera.observe()
    exposure_t = round(EXPOSURE_MS / (1000 * DT_S))
    split_tick = exposure_t + 10
    up = exposures(pose, 0., 1)[:FRAMES]
    down = exposures(pose, 0., -1)[:FRAMES]
    if not np.array_equal(up[0], down[0]) or np.array_equal(up[1], down[1]):
        raise AssertionError("the two directions need a shared start and a distinct second exposure")
    frames = {name: [EyeFrame(i * exposure_t, *pair) for i, pair in enumerate(sequence)]
              for name, sequence in (("up", up), ("down", down))}
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    adapted = AdaptedFlightVision(vision, frames["up"][0],
                                  baseline_scope="physical grating at phase 0, seated pose, pitch 18 deg")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    graph_objects = len(ctx["ids"])
    bodies = receptors + lamina + tm
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=adapted, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                 additional_ort_projections=histamine, tm2_projections=medulla)
    del ctx
    if not circuit._cuda:
        raise RuntimeError("the full brain must execute on the local CUDA path")
    traces = {}
    try:
        pilot = circuit.make_pilot(monitor_bodies=bodies)
        start = pilot.checkpoint()
        delay = circuit.reference.delay

        def observe(name, first, last):
            parts = []
            while first < last:
                image_idx = first // exposure_t
                count = min(last, (image_idx + 1) * exposure_t) - first
                pilot.advance_held(first, frames[name][image_idx], 25., count, induction=False)
                parts.append(pilot.last_trace)
                first += count
            return {field: np.concatenate([part[field] for part in parts]) for field in parts[0]}

        total = exposure_t * FRAMES
        for name in frames:
            for enabled in (True, False):
                pilot.restore(start)
                circuit.set_tm2_enabled(enabled)
                traces[name, enabled] = observe(name, 0, total)
        pilot.restore(start)
        prefix = observe("up", 0, split_tick)
        checkpoint = pilot.checkpoint()
        pending = [int(np.count_nonzero(getattr(checkpoint.circuit, key).history !=
                                       getattr(start.circuit, key).history)) for key in ("ort", "tm2")]
        # At 10 ticks after stimulus the second stage cannot yet have a signal.
        if pending[1]:
            raise AssertionError("medulla queued an evoked signal before the first lamina arrival")
        latter_split = exposure_t + 2 * delay - 1
        advance = observe("up", split_tick, latter_split)
        checkpoint = pilot.checkpoint()
        pending = [int(np.count_nonzero(getattr(checkpoint.circuit, key).history !=
                                       getattr(start.circuit, key).history)) for key in ("ort", "tm2")]
        pilot.restore(checkpoint)
        suffix = observe("up", latter_split, total)
        restored = all(np.concatenate((prefix[k], advance[k], suffix[k])).tobytes() ==
                       traces["up", True][k].tobytes() for k in suffix)
        info = {"anatomy": circuit.anatomy, "ort_config_sha256": circuit.ort.config_sha256,
                "medulla_config_sha256": circuit.tm2.config_sha256, "declared_delay_ticks": delay,
                "medulla_csr_edge_ids": list(circuit.tm2_edges)}
    finally:
        circuit.close()

    first_r = len(MOTOR_BODIES)
    first_tm = first_r + len(receptors) + len(lamina)
    parents_match = all(traces[(name, True)]["point_voltage"][:, first_r:first_tm].tobytes() ==
                        traces[(name, False)]["point_voltage"][:, first_r:first_tm].tobytes() for name in frames)
    effects = {name: traces[name, True]["point_voltage"][:, first_tm:] -
               traces[name, False]["point_voltage"][:, first_tm:] for name in frames}
    earliest = exposure_t + 2 * delay + 1
    rows = {}
    for j, body in enumerate(tm):
        evoked = np.maximum.reduce([np.abs(x[:, j]) for x in effects.values()])
        hits = np.flatnonzero(evoked > FLOOR_MV)
        rows[body] = {**enrolled[body],
                      "first_effect_tick": int(hits[0]) if hits.size else None,
                      "peak_effect_mv_by_direction": {name: float(np.max(np.abs(x[:, j])))
                                                      for name, x in effects.items()}}
    observed = [r["first_effect_tick"] for r in rows.values() if r["first_effect_tick"] is not None]
    supported_families = {r["family"] for r in rows.values() if r["first_effect_tick"] is not None}
    passed = (supported_families == set(RELAY_TO_LAMINA["T5"]) and min(observed) >= earliest
              and parents_match and restored and all(pending))
    if args.cross_column_tm9:
        passed = passed and rows[CROSS_COLUMN_TM9]["first_effect_tick"] is not None
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = args.output / "traces.npz"
    np.savez_compressed(arrays, **{f"{name}_{'live' if on else 'cut'}_{field}": values
                                  for (name, on), trace in traces.items() for field, values in trace.items()})
    result = {
        "schema": "mukha.off-native-visual-inputs.v1", "scope": "short full CUDA MaleCNS path intervention",
        "graph_sha256": GRAPH_ID, "graph_objects": graph_objects,
        "gpu": torch.cuda.get_device_name(), **info,
        "source_slice_sha256": INPUT_SHA, "projector": adapted.metadata(), "induction": False,
        "dt_ms": DT_S * 1000, "exposure_ticks": exposure_t, "ticks_per_arm": total,
        "earliest_causal_tm_tick": earliest, "tm": rows,
        "direct_tm_contact_coverage": {
            target: {"native_upstream_contacts": sum(p["contacts"] for p in pairs if p["body"] in enrolled),
                     "labeled_tm_contacts": sum(p["contacts"] for p in pairs)}
            for target, pairs in data["direct"].items()},
        "right_retinal_bodies": receptors, "lamina_bodies": lamina, "monitor_order": [*MOTOR_BODIES, *bodies],
        "l3_ort_projections": histamine, "medulla_projections": medulla,
        "eye_pair_sha256": {name: [sha256(pair.tobytes()).hexdigest() for pair in group]
                            for name, group in (("up", up), ("down", down))},
        "split_tick": latter_split, "pending_history_entries": pending, "cut_preserves_upstream_bytes": parents_match,
        "split_trace_bitwise": restored, "traces_sha256": sha256(arrays.read_bytes()).hexdigest(),
        "motor_spikes": {name: int(traces[name, True]["spikes"][:, :first_r].sum()) for name in frames},
        "engineering_pass": bool(passed), "biological_acceptance": False,
    }
    if args.cross_column_tm9:
        result["cross_column_tm9_pairs"] = CROSS_COLUMN_INPUTS
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest", "receptor-table",
                "l1-edges", "l2-edges", "slice", "cuda-toolkit-bin", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--cross-column-tm9", action="store_true",
                        help="test two pinned neighboring L3 outputs to Tm9 92079")
    result = run(parser.parse_args())
    print(result["engineering_pass"], result["gpu"], len(result["tm"]), result["pending_history_entries"])
    return 0 if result["engineering_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
