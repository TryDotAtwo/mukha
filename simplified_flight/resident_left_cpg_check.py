"""Test native left throttle from an opt-in DNg100 working point on full MaleCNS."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .resident_cpg_context_check import CANDIDATE_SHA, CpgDriveCircuit, apply_candidate, load_candidate
from .resident_passive_pitch_check import episode
from .plant import GRAVITY, RocketPlant
from .resident_pilot import MOTOR_BODIES, THROTTLE_EXTENSOR_BODY, compact_indices
from .resident_throttle_replay_check import ArchivedEvents, collect, summary
from .resident_visual_motion import DNOVS2_RIGHT, ResidentVisualMotionPilot
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


LEFT = (10056, 800173, 800863, 801884, 800061, THROTTLE_EXTENSOR_BODY)
RELAYS = (73753, 802668, 903466, 11916, 902476, 14950, 31896)
READOUTS = (*MOTOR_BODIES, DNOVS2_RIGHT, *LEFT, *RELAYS)
STEPS = 24  # 120 ms covers the expected first and second isolated extensor events.
ARMS = (("driven", True, True), ("vision_cut", True, False), ("drive_off", False, True))


class ThrottleTracePilot(ResidentVisualMotionPilot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.voltage = []

    def advance_held(self, *args, **kwargs):
        self.commands = super().advance_held(*args, **kwargs)
        self.voltage.extend(self.last_trace["point_voltage"])
        return self.commands


def make_flight(args, rays, population, owner, ids, coupling):
    body = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_actuation=True, throttle_contact=True)
    pilot = ThrottleTracePilot(owner, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                               coupling_enabled=coupling, monitor_bodies=(*LEFT, *RELAYS), left_throttle=True)
    if tuple(int(ids[index]) for index in pilot.observe) != READOUTS:
        raise RuntimeError("Expected observations do not match the live circuit access")
    return episode(RocketPlant(), body, pilot, 1)


def preflight(args, rays, population):
    from types import SimpleNamespace

    ids = np.load(args.graph_dir / "body_ids.npy", mmap_mode="r", allow_pickle=False)
    index, = compact_indices(ids, (THROTTLE_EXTENSOR_BODY,))
    reference = SimpleNamespace(dt=.1, a=math.exp(-.1 / 20.), rest=-52., reset=-52., threshold=-45.,
                                refractory=22, ordinary=np.ones(len(ids), dtype=bool),
                                sensory=np.zeros(len(ids), dtype=bool))

    class OutputFixture(ArchivedEvents):
        _point_callback = None

        def advance(self, start_tick, inputs, *, induction, observe_nodes):
            observed = super().advance(start_tick, inputs, induction=induction, observe_nodes=observe_nodes)
            observed["point_voltage"] = np.full(observed["spikes"].shape, -52.)
            return observed

    owner = OutputFixture([(tick, index) for tick in (92, 207, 328)])
    owner.reference = reference
    flight = make_flight(args, rays, population, owner, ids, True)
    history = collect(flight, 0, 8)
    stats = summary(history, history[0][0][2], READOUTS.index(THROTTLE_EXTENSOR_BODY))
    if stats["observed_motor_event_ticks"] != [92, 207, 328] or stats["peak_thrust_n"] <= 0.:
        raise RuntimeError("The preflight motor fixture did not move the physical throttle")
    print(json.dumps({"preflight_only": True, "fixture_motor_ticks": stats["observed_motor_event_ticks"],
                      "fixture_first_throttle_tick": stats["first_nonzero_applied_throttle_sample_tick"],
                      "fixture_peak_thrust_n": stats["peak_thrust_n"]}), flush=True)


def run(args):
    start = time.monotonic()
    candidate = load_candidate()
    if candidate["bodies_by_group"]["left"] != list(LEFT):
        raise ValueError("The left motor map differs from the source candidate")
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    if args.preflight:
        preflight(args, rays, population)
        return

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    if candidate["graph_id"] != GRAPH_ID:
        raise ValueError("The candidate comes from a different graph")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    edges = apply_candidate(ctx, candidate, side="left")
    if len(edges) != 16:
        raise ValueError("The left experiment expects exactly sixteen rebound edges")
    ids = ctx["ids"]
    owner = CpgDriveCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library, driver=LEFT[0])
    del ctx
    initial_cns = owner.checkpoint()
    traces, stats, starts = {}, {}, {}
    for name, drive, coupling in ARMS:
        owner.restore(initial_cns)
        owner.delta_mv = owner.drive_mv if drive else 0.
        flight = make_flight(args, rays, population, owner, ids, coupling)
        initial_body = flight.cockpit.observe()
        starts[name] = sha256(flight.eyes.right_rgb.tobytes()).hexdigest()
        history = collect(flight, 0, STEPS)
        body, plant, spikes = [np.asarray(rows) for rows in history]
        voltage = np.asarray(flight.pilot.voltage)
        if spikes.shape != (STEPS * flight.neural_ticks, len(READOUTS)) or voltage.shape != spikes.shape:
            raise RuntimeError("The pilot returned an incomplete neural trace")
        stats[name] = summary(history, initial_body.left_knee_rad, READOUTS.index(THROTTLE_EXTENSOR_BODY))
        stats[name]["spike_ticks"] = {str(cell): np.flatnonzero(spikes[:, col]).tolist()
                                     for col, cell in enumerate(READOUTS)}
        stats[name]["voltage_peak_mv"] = dict(zip(map(str, READOUTS), voltage.max(axis=0).tolist(), strict=True))
        traces.update({f"{name}_{label}": value for label, value in
                       (("body", body), ("plant", plant), ("spikes", spikes), ("voltage", voltage))})
        print(name, stats[name], flush=True)

    if len(set(starts.values())) != 1:
        raise RuntimeError("The three arms do not have a common physical optical start")
    if not all(stats[arm]["spike_ticks"][str(LEFT[0])] for arm in ("driven", "vision_cut")):
        raise RuntimeError("The specified DNg100 input failed to engage in the two driven arms")
    args.output.mkdir(exist_ok=True, parents=True)
    trace = args.output / "left_cpg_traces.npz"
    np.savez_compressed(trace, **traces)
    contrast = traces["driven_plant"][:, 1:] - traces["vision_cut_plant"][:, 1:]
    result = {"scope": "Diagnostic left DNg100 drive and selective author-scale edges on full MaleCNS. "
                       "Existing left muscle, passive throttle, and RocketPlant. Induction and heat off.",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25587572,
              "candidate_sha256": CANDIDATE_SHA, "visual_parent_sha256": visual_parent,
              "readouts": READOUTS, "edge_rows": edges, "start_right_frame_sha256": starts,
              "dng_increment_per_tick_mv": owner.drive_mv, "arms": stats,
              "max_vision_contrast_applied_throttle_and_thrust": np.abs(contrast).max(axis=0).tolist(),
              "trace_sha256": sha256(trace.read_bytes()).hexdigest(), "wall_s": time.monotonic() - start}
    with (args.output / "left_cpg_result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
