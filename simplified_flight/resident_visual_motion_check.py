"""Commission live optics through DNOVS2 to first VNC inputs on full MaleCNS CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import MOTOR_BODIES, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_visual_motion import DNOVS2_RIGHT, ResidentVisualMotionPilot
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


RELAYS = ((821195, 5, 24810553), (817309, 4, 24733981), (73753, 6, 13077887))
RELAY_BODIES = tuple(body for body, _, _ in RELAYS)
READOUTS = (*MOTOR_BODIES, DNOVS2_RIGHT, *RELAY_BODIES)
ARMS = (("positive", 8., True), ("negative", -8., True), ("positive_cut", 8., False))
STEPS = 33
SPLIT = 28
RESTART_STEPS = 2
FLOOR_MV = 1e-11


class NoDirectPointDrive:
    def project(self, eyes):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)


def verify_relays(ctx):
    pre, *posts = compact_indices(ctx["ids"], (DNOVS2_RIGHT, *RELAY_BODIES))
    for post, (body, count, edge) in zip(posts, RELAYS, strict=True):
        if (not ctx["row"][post] <= edge < ctx["row"][post + 1]
                or int(ctx["col"][edge]) != pre or int(ctx["counts"][edge]) != count
                or ctx["weight"][edge] != .02 * count
                or edge in ctx["pairs"]["edge_ids"]):
            raise ValueError(f"ordinary DNOVS2 edge to {body} differs from the protocol")


def read_steps(flight, steps):
    rows = []
    for _ in range(steps):
        craft, body = flight.advance()
        rows.append(dict(flight.pilot.last_trace, vs=flight.pilot.last_vs,
                         physical=np.array([[flight.plant.pitch_rad, craft.angular_velocity[1],
                                             craft.applied[1], body.controls.pitch]])))
    return {field: np.concatenate([row[field] for row in rows]) for field in rows[0]}


def summarize(rows, delay, coefficient):
    dn = READOUTS.index(DNOVS2_RIGHT)
    event_ticks = np.flatnonzero(rows["spikes"][:, dn])
    if len(event_ticks) < 3:
        raise AssertionError("tonic DNOVS2 did not reach the declared working state")
    first_emit = int(event_ticks[0])
    first_arrival = first_emit + delay
    changes = {}
    for body, count, _ in RELAYS:
        col = READOUTS.index(body)
        syn = rows["point_synapse"][:, col]
        voltage = rows["point_voltage"][:, col]
        applied = np.flatnonzero(np.abs(syn) > FLOOR_MV)
        integrated = np.flatnonzero(np.abs(voltage + 52.) > FLOOR_MV)
        if (len(applied) == 0 or int(applied[0]) != first_arrival
                or len(integrated) == 0 or int(integrated[0]) != first_arrival + 1
                or not math.isclose(syn[first_arrival], .02 * count, rel_tol=0, abs_tol=FLOOR_MV)
                or not math.isclose(voltage[first_arrival + 1] + 52., coefficient * .02 * count,
                                    rel_tol=0, abs_tol=FLOOR_MV)):
            raise AssertionError(f"unexpected first arrival/integration at body {body}")
        changes[str(body)] = {"arrival_tick": int(applied[0]), "integrated_tick": int(integrated[0]),
                              "first_trace_delta": float(syn[first_arrival]),
                              "peak_mv_from_rest": float((voltage + 52.).max()),
                              "spike_count": int(rows["spikes"][:, col].sum())}
    motor_spikes = rows["spikes"][:, :len(MOTOR_BODIES)].sum(axis=0)
    tail = rows["physical"][-1]
    return {"dn_spike_ticks": event_ticks.tolist(), "last_complete_isi_ticks": int(np.diff(event_ticks)[-1]),
            "relays": changes, "motor_spike_count_by_body": dict(zip(map(str, MOTOR_BODIES), motor_spikes.tolist())),
            "signed_pitch_at_end_rad": float(tail[0]), "peak_applied_pitch_command": float(abs(rows["physical"][:, 2]).max())}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    verify_relays(ctx)
    ids = ctx["ids"]
    owner = CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library, sparse_point_route=True)
    del ctx
    initial = owner.checkpoint()
    traces, summaries = {}, {}
    restart_exact = False
    for name, angle, coupling in ARMS:
        owner.restore(initial)
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                       neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY)
        pilot = ResidentVisualMotionPilot(owner, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                          coupling_enabled=coupling, monitor_bodies=RELAY_BODIES)
        flight = EmbodiedFlight(PitchBench(math.radians(angle)), body, pilot, (5., 3.),
                                attitude_grating=GratingProgram(0.))
        print(f"Running {name} from the common MaleCNS parent", flush=True)
        first = read_steps(flight, SPLIT)
        if name == "negative":
            saved = flight.checkpoint()
        tail = read_steps(flight, STEPS - SPLIT)
        rows = {field: np.concatenate((first[field], tail[field])) for field in first}
        if name == "negative":
            flight.restore(saved)
            restarted = read_steps(flight, RESTART_STEPS)
            restart_exact = all(restarted[field].tobytes() == tail[field][:len(restarted[field])].tobytes()
                                for field in tail)
            if not restart_exact:
                raise AssertionError("restore failed to reproduce the active eye/DN/VNC state")
        summaries[name] = summarize(rows, owner.reference.delay, owner.reference.c)
        traces.update({f"{name}_{field}": values for field, values in rows.items()})
        print(json.dumps({name: summaries[name]}, allow_nan=False), flush=True)

    pos, neg, cut = [summaries[name]["last_complete_isi_ticks"] for name, _, _ in ARMS]
    archive_path = args.output / "visual_motion_traces.npz"
    np.savez_compressed(archive_path, **traces)
    result = {"schema": "mukha.resident-visual-motion-acute.v1", "scope": "experimental live right eye → "
              "VS → DN on full MaleCNS CPU; tonic and visual fraction conditional; ordinary downstream weights",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25_587_572,
              "induction": False, "apl": True, "clock_ticks": STEPS * 50, "visual_parent_sha256": visual_parent,
              "arms": summaries, "positive_cut_negative_isi_ordered": pos > cut > neg,
              "split_restore_trace_bitwise": restart_exact, "relay_edges": RELAYS, "readouts": READOUTS,
              "route_counts": owner.reference.point_route.path_counts,
              "trace_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
              "wall_s": time.monotonic() - start}
    (args.output / "visual_motion_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
