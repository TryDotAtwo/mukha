"""Compare eyes intact and VS cut while a passive spring sustains lever contact."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .loaded_pitch_visual_check import ForceTracePilot, READOUTS, contrast, force_totals, metrics, record
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import MOTOR_BODIES, RightKneeInput
from .resident_pitch_check import CpuCircuit
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


STEPS = 20


def episode(bench, body, pilot, polarity):
    return EmbodiedFlight(bench, body, pilot, (5., 3.), attitude_grating=GratingProgram(0., polarity))


def run(args):
    start = time.monotonic()
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    neutral_body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                           right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                           pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    neutral_opening = neutral_body.observe().right_knee_opening_rad
    if not args.preflight:
        from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        ids = ctx["ids"]
        owner = CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library, sparse_point_route=True)
        del ctx
        common_cns = owner.checkpoint()

    runs, traces = {}, {}
    for tilt in (-12, 12):
        body = prepare_passive_pitch_start(args.body, args.asset_manifest, tilt)
        saved = body.snapshot()
        face = int(tilt > 0)
        pose = body.observe()
        force = force_totals(pose.pitch_contact_normal_force_model_units)
        if saved.tick != 0 or not force[face] > 0. or force[1 - face] != 0.:
            raise RuntimeError("Passive fixture does not start on the correct face")
        if args.preflight:
            print(json.dumps({"tilt_deg": tilt, "force": force, "body_model_identity": body.model_identity}), flush=True)
            continue
        data = {"start": {"pitch_deg": tilt, "force": force, "body_model_identity": body.model_identity,
                          "initial_body_sha256": sha256(saved.integration_f64_le).hexdigest(),
                          "neutral_opening_rad": neutral_opening}}
        traces[f"{tilt}_initial_integration"] = np.frombuffer(saved.integration_f64_le, dtype="<f8")
        arm_rows, stats = {}, {}
        for arm, coupling in (("moving", True), ("vision_cut", False)):
            owner.restore(common_cns)
            body.restore(saved)
            bench = PitchBench(math.radians(tilt))
            pilot = ForceTracePilot(owner, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                    coupling_enabled=coupling, monitor_bodies=READOUTS[len(MOTOR_BODIES) + 1:],
                                    right_knee=RightKneeInput(neutral_opening, 2.))
            flight = episode(bench, body, pilot, -1 if tilt < 0 else 1)
            rows = record(flight, STEPS)
            arm_rows[arm] = rows
            stats[arm] = metrics(rows, face)
            stats[arm]["minimum_force_by_face"] = rows["force"].min(axis=0).tolist()
            stats[arm]["minimum_opening_rad"] = float(rows["opening"].min())
            stats[arm]["maximum_opening_rad"] = float(rows["opening"].max())
            stats[arm]["peak_active_motor_command"] = rows["activation"].max(axis=0).tolist()
            traces.update({f"{tilt}_{arm}_{field}": values for field, values in rows.items()})
            print(tilt, arm, stats[arm], flush=True)
        observed = contrast(arm_rows["moving"], arm_rows["vision_cut"])
        first_diff = observed["first_differing_motor_spike_tick"]
        if first_diff is None and not np.array_equal(arm_rows["moving"]["right_eye_sha256"],
                                                     arm_rows["vision_cut"]["right_eye_sha256"]):
            raise RuntimeError("Matched frame streams diverged without a motor difference")
        full_contact = all(case["initial_face_contact_first_lost_tick"] is None for case in stats.values())
        opened_other_face = any(case["peak_force_by_face"][1 - face] > 1.e-12 for case in stats.values())
        data.update(arms=stats, contrast=observed, sustained_target_contact=full_contact and not opened_other_face)
        runs[str(tilt)] = data

    if args.preflight:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output / "passive_pitch_traces.npz"
    np.savez_compressed(trace, **traces)
    result = {"scope": "Live full MaleCNS on matched passive-load snapshots. No artificial motor events or earlier "
                       "motor activation. Spring bias, VS coupling and proprioceptive gain are diagnostic.",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25_587_572,
              "visual_parent_sha256": visual_parent, "traces_sha256": sha256(trace.read_bytes()).hexdigest(),
              "readouts": READOUTS, "runs": runs, "wall_s": time.monotonic() - start}
    with (args.output / "passive_pitch_result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())

