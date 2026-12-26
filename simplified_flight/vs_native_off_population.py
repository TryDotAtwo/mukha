"""Trace right-eye OFF population input to VS 10112 on resident full MaleCNS."""

import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_t5_check import PARENT_SHA
from .resident_lamina_ort_check import EDGE_SHA
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .t5_cabin_grating_check import EXPOSURE_MS, exposures
from .vs_visual_population import Anatomy, RELAY_TO_LAMINA, VS


FLOOR_MV = 1e-8
DT_MS = .1


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def off_paths(anatomy, l2_table):
    retinal_l2 = l2_table.read_bytes()
    if hashlib.sha256(retinal_l2).hexdigest() != EDGE_SHA["l2"]:
        raise ValueError("unrecognized first-synapse L2 table")
    direct = anatomy.typed(anatomy.inputs(VS), "T5d")
    onto_vs = anatomy.typed(anatomy.inputs(VS), "LPi34")
    opponent = [(body, lpi, contacts) for lpi, _, _ in onto_vs
                for body, _, contacts in anatomy.typed(anatomy.inputs(lpi), "T5c")]
    motion = sorted({body for body, _, _ in direct + opponent if anatomy.side[body] == "R"})
    known_l2 = {int(row["l2_body_id"]) for row in csv.DictReader(StringIO(retinal_l2.decode("utf-8")))
                if anatomy.receptors.get(int(row["r16_body_id"]), (None,))[0] == "R"}
    first = set()
    medulla = set()
    direction = set()
    lamina_families = RELAY_TO_LAMINA["T5"]
    for cell in motion:
        for tm, _, count in anatomy.inputs(cell):
            kind = anatomy.kind[tm]
            if anatomy.side[tm] != "R" or kind not in lamina_families:
                continue
            family = lamina_families[kind]
            for lamina, _, contacts in anatomy.typed(anatomy.inputs(tm), family):
                if anatomy.side[lamina] != "R":
                    continue
                if family == "L2":
                    if lamina not in known_l2:
                        continue
                else:
                    feeds = [(r, lamina, n) for r, _, n in anatomy.inputs(lamina)
                             if anatomy.receptors.get(r, (None,))[0] == "R"]
                    if not feeds:
                        continue
                    first.update(feeds)
                medulla.add((lamina, tm, contacts))
                direction.add((tm, cell, count))
    if not {117828, 126817} <= {post for _, post, _ in direction}:
        raise ValueError("the population lost the two validated T5 cells")
    paths = {"retina_to_l3": sorted(first), "lamina_to_tm": sorted(medulla), "tm_to_t5": sorted(direction)}
    endpoints = {"T5d_to_VS": [(body, VS, count) for body, _, count in direct], "T5c_to_LPi": opponent}
    return paths, endpoints


def observe_population(pilot, frames, start):
    step = round(EXPOSURE_MS / DT_MS)
    rows = []
    for i, pair in enumerate(frames):
        tick = start + i * step
        pilot.advance_held(tick, EyeFrame(tick, *pair), 25., step, induction=False)
        rows.append(pilot.last_trace["point_voltage"][:, len(MOTOR_BODIES):])
    return np.concatenate(rows)


def rates(traces, bodies, endpoints):
    t5 = np.array(bodies)
    up = traces["up"] - traces["still"]
    down = traces["down"] - traces["still"]
    direction_peaks = np.maximum(0., [up.max(axis=0), down.max(axis=0)])
    directional = direction_peaks.sum(axis=0) > FLOOR_MV
    responsive = np.maximum(np.abs(up).max(axis=0), np.abs(down).max(axis=0)) > FLOOR_MV
    results = {}
    for key, edges in endpoints.items():
        rows = {pre for pre, _, _ in edges}
        selected = np.isin(t5, sorted(rows))
        elig = selected & directional
        preferred, other = direction_peaks if key == "T5c_to_LPi" else direction_peaks[::-1]
        scores = (preferred[elig] - other[elig]) / (preferred[elig] + other[elig])
        active = set(t5[selected & responsive].tolist())
        results[key] = {
            "total_bodies": len(rows), "routed_bodies": int(selected.sum()), "responding_bodies": len(active),
            "total_contacts": sum(count for _, _, count in edges),
            "reached_contacts": sum(count for pre, _, count in edges if pre in active),
            "positive_peak_bodies": len(scores), "mean_preferred_peak_index": float(scores.mean()) if len(scores) else None,
            "body_count_preferred_peak_index_ge_0_05": int(np.sum(scores >= .05)),
            "median_evoked_peak_mv": float(np.median(np.maximum(preferred, other)[selected])),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges",
                "l2-edges", "cuda-toolkit-bin", "body", "asset-manifest", "parent", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--author-vertical", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    parent_path = args.parent / "result.json"
    if digest(parent_path) != PARENT_SHA:
        raise ValueError("the previous native OFF run differs")
    parent = json.loads(parent_path.read_bytes())
    if parent["engineering_pass"] is not True:
        raise ValueError("the previous native OFF run failed")
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    paths, endpoints = off_paths(anatomy, args.l2_edges)
    monitors = sorted({post for _, post, _ in paths["tm_to_t5"]})
    coverage = {key: {"pairs": len(rows), "contacts": sum(row[2] for row in rows)} for key, rows in paths.items()}
    del anatomy

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    from .cockpit import Cockpit
    from .plant import GRAVITY

    if GRAPH_ID != parent["graph_sha256"]:
        raise ValueError("runtime graph differs from native OFF parent")
    body = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    up = exposures(body.observe(), 0., 1)
    down = np.concatenate((up[:1], up[:0:-1]))
    if len(up) != 50 or any(hashlib.sha256(pair.tobytes()).hexdigest() != expected
                            for pair, expected in zip(up, parent["eye_pair_sha256"]["up"])):
        raise ValueError("retinal pixels differ from the validated physical grating")
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    if vision.identity != parent["projector"]["vision_identity"]:
        raise ValueError("the legacy receptor sampler identity differs")
    if args.author_vertical:
        vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy", author_vertical=True)
    adapted = AdaptedFlightVision(vision, EyeFrame(0, *up[0]), baseline_scope="pinned right-eye grating phase zero",
                                  contrast_gain=parent["projector"]["contrast_gain"])
    sampled = np.stack([adapted.project(EyeFrame(i, *pair))[1] for i, pair in enumerate(up)])
    visibly_changed = int((np.ptp(sampled, axis=0) > 1e-8).sum())
    if visibly_changed == 0:
        raise ValueError("physical grating does not drive the pinned sampled receptors")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    c = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                           projector=adapted, cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
                           additional_ort_projections=paths["retina_to_l3"], tm2_projections=paths["lamina_to_tm"],
                           t5_projections=paths["tm_to_t5"])
    del ctx
    try:
        meta = {"graph_sha256": GRAPH_ID, "graph_objects": len(c.body_ids),
                "routed_t5_bodies": len(monitors), "paths": coverage, "changing_receptor_inputs": visibly_changed,
                "dt_ms": c.reference.dt, "receptor_identity": vision.identity, "scope": "native right OFF only"}
        meta["author_vertical"] = args.author_vertical
        if c.reference.dt != DT_MS:
            raise ValueError("unexpected runtime tick")
        if args.preflight:
            print(json.dumps(meta))
            return
        import torch

        meta["gpu"] = torch.cuda.get_device_name()
        if c._cuda is None or "RTX 3070" not in meta["gpu"]:
            raise RuntimeError("the resident population run requires local RTX 3070")
        pilot = c.make_pilot(monitor_bodies=monitors)
        initial = pilot.checkpoint()
        epoch = {}
        for arm, images in (("still", np.broadcast_to(up[:1], up.shape)), ("up", up), ("down", down)):
            pilot.restore(initial)
            epoch[arm] = observe_population(pilot, images, 0)
            print("Completed", arm, flush=True)
        measures = rates(epoch, monitors, endpoints)
        baseline = epoch["still"]
        cutoff = EXPOSURE_MS / DT_MS + 3 * c.reference.delay + 2
        gate = (float(np.abs(baseline - baseline[0]).max()) <= FLOOR_MV
                and all(np.array_equal(epoch[arm][:int(cutoff)], baseline[:int(cutoff)]) for arm in ("up", "down"))
                and all(m["responding_bodies"] > 0 for m in measures.values()))
        args.output.mkdir(exist_ok=False)
        archive = args.output / "traces.npz"
        np.savez_compressed(archive, bodies=np.array(monitors, dtype=np.int64), **epoch)
        associations = args.output / "paths.json"
        associations.write_text(json.dumps({**paths, **endpoints}, separators=(",", ":")) + "\n", encoding="utf-8")
        result = {**meta, "engineering_pass": gate, "native_vs_connected": False, "biological_acceptance": False,
                  "recruitment": measures, "first_possible_effect_tick": int(cutoff), "step_ms": EXPOSURE_MS,
                  "parent_sha256": PARENT_SHA, "program_sha256": digest(Path(__file__)),
                  "graded_route_source_sha256": digest(Path(__file__).with_name("resident_ort_pilot.py")),
                  "eye_sampler_source_sha256": digest(Path(__file__).with_name("flight_vision.py")),
                  "traces_sha256": digest(archive), "paths_sha256": digest(associations)}
        (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result, allow_nan=False))
        if not gate:
            raise RuntimeError(f"inspect failed control in {args.output / 'result.json'}")
    finally:
        c.close()


if __name__ == "__main__":
    main()
