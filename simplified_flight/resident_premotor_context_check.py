"""Matched synthetic premotor input in the live embodied MaleCNS CPU loop."""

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
from .premotor_phase_check import BACKGROUND, RELAY, verify_edges
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES, MOTOR_BODIES, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_visual_motion import DNOVS2_RIGHT, ResidentVisualMotionPilot
from .resident_visual_motion_check import NoDirectPointDrive, read_steps
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


CONTEXT = tuple(edge[0] for edge in BACKGROUND)
DOWNSTREAM = (800504, 800342, 31103, 906096)
MONITORS = (RELAY, *CONTEXT, *DOWNSTREAM)
READOUTS = (*MOTOR_BODIES, DNOVS2_RIGHT, *MONITORS)
PERIOD = 67
DRIVE_MV = 8.0
ARMS = (("positive", 8., True), ("positive_cut", 8., False),
        ("negative", -8., True), ("negative_cut", -8., False))
STEPS = 33


class MatchedContextCircuit(CpuCircuit):
    """Time-controlled perturbation ending at identified premotor inputs."""

    def __init__(self, ctx, boundary_dir, *, apl_native_library):
        super().__init__(ctx, boundary_dir, apl_native_library=apl_native_library, sparse_point_route=True)
        self.context_nodes = np.asarray(compact_indices(ctx["ids"], CONTEXT), dtype=np.intp)
        self.phases = PERIOD * np.arange(len(CONTEXT)) // len(CONTEXT)

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        # Target the phase's preceding tick: the native threshold reads the voltage on the next tick.
        ticks = start_tick + np.arange(len(point_inputs))
        row, column = np.nonzero((ticks[:, None] + 1) % PERIOD == self.phases)
        nodes = self.context_nodes[column]
        old = point_inputs[row, nodes]
        point_inputs[row, nodes] += DRIVE_MV
        try:
            return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        finally:
            point_inputs[row, nodes] = old


def arm_summary(rows, angle):
    spikes, physical = rows["spikes"], rows["physical"]
    event_counts = {str(body): int(spikes[:, k].sum()) for k, body in enumerate(READOUTS)}
    return {
        "event_count": event_counts,
        "peak_voltage_mv": dict(zip(map(str, READOUTS), rows["point_voltage"].max(axis=0).tolist(), strict=True)),
        "extensor_events": sum(event_counts[str(body)] for body in EXTENSOR_BODIES),
        "flexor_events": sum(event_counts[str(body)] for body in FLEXOR_BODIES),
        "absolute_pitch_reduction_deg": abs(angle) - abs(math.degrees(physical[-1, 0])),
        "final_pitch_rate_rad_s": float(physical[-1, 1]),
        "peak_applied_pitch_command": float(np.abs(physical[:, 2]).max()),
    }


def contrast(live, cut, live_summary, cut_summary, correcting):
    sources = [READOUTS.index(body) for body in CONTEXT]
    relay = READOUTS.index(RELAY)
    difference = np.flatnonzero(live["spikes"][:, relay] != cut["spikes"][:, relay])
    ext = live_summary["extensor_events"] - cut_summary["extensor_events"]
    flex = live_summary["flexor_events"] - cut_summary["flexor_events"]
    return {
        "same_context_source_spikes": np.array_equal(live["spikes"][:, sources], cut["spikes"][:, sources]),
        "context_differing_event_ticks": int(np.any(live["spikes"][:, sources] != cut["spikes"][:, sources],
                                                   axis=1).sum()),
        "relay_first_differing_event_tick": int(difference[0]) if len(difference) else None,
        "relay_differing_event_ticks": len(difference),
        "extensor_count_delta": ext,
        "flexor_count_delta": flex,
        "corrective_pool_net_delta": ext - flex if correcting == "extension" else flex - ext,
        "pitch_reduction_vs_cut_deg": live_summary["absolute_pitch_reduction_deg"] -
        cut_summary["absolute_pitch_reduction_deg"],
    }


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    clock = time.monotonic()
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    verify_edges(ctx["ids"], ctx["row"], ctx["col"], ctx["counts"], ctx["pairs"]["edge_ids"])
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    ids = ctx["ids"]
    circuit = MatchedContextCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
    del ctx
    start = circuit.checkpoint()
    arms, summaries = {}, {}
    for name, angle, visually_coupled in ARMS:
        circuit.restore(start)
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                       right_knee_passive_centering=True, neck_reference_support=True,
                       rest_gravity_mm_s2=-1000. * GRAVITY)
        neural = ResidentVisualMotionPilot(circuit, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                           coupling_enabled=visually_coupled, monitor_bodies=MONITORS)
        flight = EmbodiedFlight(PitchBench(math.radians(angle)), body, neural, (5., 3.),
                                attitude_grating=GratingProgram(0.))
        steps = 2 if args.preflight else STEPS
        print(f"{name} start, {steps} physical steps", flush=True)
        arms[name] = read_steps(flight, steps)
        summaries[name] = arm_summary(arms[name], angle)
        if min(summaries[name]["event_count"][str(body)] for body in CONTEXT) <= 0:
            raise AssertionError(f"{name}: at least one context source did not emit")
        print(json.dumps(summaries[name], allow_nan=False), flush=True)
        if args.preflight:
            return

    comparisons = {key: contrast(arms[key], arms[key + "_cut"], summaries[key], summaries[key + "_cut"], which)
                   for key, which in (("positive", "extension"), ("negative", "flexion"))}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "premotor_context_traces.npz"
    np.savez_compressed(trace, **{f"{arm}_{field}": values for arm, rows in arms.items() for field, values in rows.items()})
    result = {
        "schema": "mukha.resident-premotor-context.v1",
        "scope": "live right eye and physical knee with synthetic premotor context on full MaleCNS",
        "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25_587_572,
        "induction": False, "apl": True, "visual_parent_sha256": visual_parent, "readouts": READOUTS,
        "background_edges": BACKGROUND, "source_pulse_mv": DRIVE_MV, "source_period_ticks": PERIOD,
        "source_phase_ticks": circuit.phases.tolist(), "clock_ticks": circuit.tick,
        "arms": summaries, "matched_optical_contrasts": comparisons,
        "point_route_paths": circuit.reference.point_route.path_counts,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "wall_s": time.monotonic() - clock,
    }
    (output / "premotor_context_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest", "visual-worker",
                 "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
