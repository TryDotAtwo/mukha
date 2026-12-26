"""Test premotor recruitment at a declared right extensor working point."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .capture import FlightRecorder
from .cockpit import Cockpit
from .loaded_pitch_visual_check import ForceTracePilot, first_delta, metrics, record
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_cpg_context_check import CANDIDATE_SHA, CORE, READOUTS, TILT, CpgDriveCircuit, apply_candidate, load_candidate
from .resident_passive_pitch_check import episode
from .resident_pilot import MOTOR_BODIES, RightKneeInput, compact_indices
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


MOTOR = 815678
EDGE = (903216, MOTOR, 51, 24667022)
BIAS_EQUILIBRIUM_MV = 4.
STEPS = 20
ARMS = (("combined", True, False), ("bias_only", False, False), ("edge_cut", True, True))


class BiasedMotorCircuit(CpgDriveCircuit):
    def __init__(self, ctx, boundary_dir, *, apl_native_library, cuda_toolkit_bin=None):
        super().__init__(ctx, boundary_dir, apl_native_library=apl_native_library, cuda_toolkit_bin=cuda_toolkit_bin)
        self.motor, = compact_indices(ctx["ids"], (MOTOR,))
        self.bias = BIAS_EQUILIBRIUM_MV * (1. - float(self.reference.a))

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if (point_inputs[:, self.motor] != 0.).any():
            raise ValueError("The test motor requires a dedicated subthreshold bias")
        point_inputs[:, self.motor] = self.bias
        try:
            return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        finally:
            point_inputs[:, self.motor] = 0.


def run(args):
    clock = time.monotonic()
    candidate = load_candidate()
    rays, population, parent = accepted_population(args.visual_worker, args.visual_parent)
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, TILT)
    origin = body.snapshot()
    if origin.tick != 0 or sum(body.observe().pitch_contact_normal_force_model_units[1]) <= 0.:
        raise RuntimeError("The preloaded right extensor face is not engaged")
    neutral = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    knee = RightKneeInput(neutral.observe().right_knee_opening_rad, 2.)
    if args.preflight:
        print("Right motor bias probe resolves the common loaded body and optical inputs", flush=True)
        return

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    if GRAPH_ID != candidate["graph_id"]:
        raise ValueError("The candidate comes from a different graph")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    edges = apply_candidate(ctx, candidate)
    if tuple(EDGE) not in map(tuple, edges):
        raise ValueError("The predeclared edge is not present in the 14-pair candidate")
    ids = ctx["ids"]
    traces, summaries = {}, {}
    video = None
    args.output.mkdir(exist_ok=True, parents=True)
    for arm, driver_on, cut in ARMS:
        if cut:
            ctx["weight"][EDGE[-1]] = 0.
        circuit = BiasedMotorCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
        circuit.delta_mv = circuit.drive_mv if driver_on else 0.
        body.restore(origin)
        pilot = ForceTracePilot(circuit, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                coupling_enabled=True, monitor_bodies=READOUTS[len(MOTOR_BODIES) + 1:],
                                right_knee=knee)
        flight = episode(PitchBench(math.radians(TILT)), body, pilot, 1)
        if arm == "combined" and args.record:
            video = FlightRecorder(args.output / "diagnostic_capture", target_xy=flight.target_xy,
                                   optics=flight.optics, label="DIAGNOSTIC | Tonic input and right extensor bias",
                                   fps=50)
            rows = record(flight, STEPS, capture=video.capture)
        else:
            rows = record(flight, STEPS)
        traces[arm] = rows
        stats = metrics(rows, 1)
        stats["event_ticks"] = {str(cell): np.flatnonzero(rows["spikes"][:, col]).tolist()
                                for col, cell in enumerate(READOUTS)}
        stats["peak_extensor_voltage_mv"] = float(rows["point_voltage"][:, READOUTS.index(MOTOR)].max())
        summaries[arm] = stats
        print(arm, stats, flush=True)
        del flight, pilot, circuit

    if any(traces[arm]["right_eye_sha256"][0] != traces["combined"]["right_eye_sha256"][0] for arm in traces):
        raise RuntimeError("The starting image differs among arms")
    if any(not summaries[arm]["event_ticks"][str(CORE[0])] for arm in ("combined", "edge_cut")):
        raise RuntimeError("The DNg100 positive stimulus did not engage")
    contrasts = {}
    for control in ("bias_only", "edge_cut"):
        a, b = traces["combined"], traces[control]
        motor_spikes = slice(len(MOTOR_BODIES))
        contrasts[control] = {"first_differing_motor_tick": first_delta(a["spikes"][:, motor_spikes],
                                                                        b["spikes"][:, motor_spikes]),
                              "first_differing_contact_force_tick": first_delta(a["force"], b["force"], 1e-12),
                              "peak_abs_pitch_command_difference": float(np.abs(a["bench"][:, 1] - b["bench"][:, 1]).max()),
                              "additional_signed_pitch_reduction_deg": summaries[control]["final_pitch_deg"] -
                                                                       summaries["combined"]["final_pitch_deg"]}
    trace = args.output / "right_motor_margin_traces.npz"
    np.savez_compressed(trace, **{f"{arm}_{field}": array for arm, rows in traces.items()
                                 for field, array in rows.items()})
    result = {"scope": "Diagnostic working point: prescribed constant input on DNg100 and 4 mV equilibrium "
                       "bias on the ordinary extensor. No prescribed spikes, heat or induction.",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25587572,
              "parent_cpg_sha256": CANDIDATE_SHA, "visual_parent_sha256": parent,
              "bias_equilibrium_mv": BIAS_EQUILIBRIUM_MV, "edge_cut": EDGE, "readouts": READOUTS,
              "initial_pitch_deg": TILT, "arms": summaries, "contrasts": contrasts,
              "trace_sha256": sha256(trace.read_bytes()).hexdigest(), "wall_s": time.monotonic() - clock}
    with (args.output / "right_motor_margin_result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    if video is not None:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--record", action="store_true")
    run(parser.parse_args())
