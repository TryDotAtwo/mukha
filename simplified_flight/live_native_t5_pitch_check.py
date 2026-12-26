"""Run the pinned native T5 pathway in the physical pitch cockpit on RTX 3070."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, DT_S
from .embodied import EmbodiedFlight
from .flight_vision import FlightVision
from .grating_attitude import GratingProgram
from .grating_attitude_live_check import TARGET
from .native_t5_check import INPUT_SHA, PARENT_SHA, T5, read_bytes, same_bytes
from .off_eye_inputs_check import FLOOR_MV
from .passive_pitch_contact_check import FACES, SPRING_REFERENCES_RAD, _SilentPilot, prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES


T5_REFERENCE_SHA = "002e50d09927ca1227c0a5f2b12252bbdf71a74ff6435b5e94f9adb87d0dbad0"
DESCENDING_BODIES = (30166, 10112, 11872, 10059)  # LPi, VS, DNOVS2, DNOVS1
WINDOW_STEPS = 16  # 80 physical ms
SPLIT_STEP = 6    # 30 physical ms, after the first changing eye exposure
MECHANICS_COLUMNS = ("first_tick", "next_tick", "applied_pitch", "next_pitch", "stick_rad",
                     "knee_opening_rad", "front_contact_count", "back_contact_count",
                     "craft_pitch_rad", "craft_pitch_rate_rad_s")


def _inputs(args):
    parent = json.loads(read_bytes(args.parent / "result.json", PARENT_SHA))
    reference = json.loads(read_bytes(args.t5_reference / "result.json", T5_REFERENCE_SHA))
    anatomy = json.loads(read_bytes(args.slice, INPUT_SHA))
    tm = tuple(sorted(map(int, parent["tm"])))
    sources = set(tm)
    routes = [(pair["body"], int(target), pair["contacts"]) for target in T5
              for pair in anatomy["direct"][target] if pair["body"] in sources]
    if (parent["engineering_pass"] is not True or reference["engineering_pass"] is not True
            or parent["graph_sha256"] != reference["graph_sha256"]
            or reference["parent_result_sha256"] != PARENT_SHA or reference["anatomy_sha256"] != INPUT_SHA
            or [list(route) for route in routes] != reference["t5_route"]):
        raise ValueError("the current T5 route is not the pinned native reference")
    return parent, reference, tm, routes


def _frame_digest(eyes):
    return tuple(sha256(frame.tobytes()).hexdigest() for frame in (eyes.left_rgb, eyes.right_rgb))


def _initial_body(args):
    settled = prepare_passive_pitch_start(args.body, args.asset_manifest, args.tilt_deg)
    snapshot = settled.snapshot()
    forces = settled.observe().pitch_contact_normal_force_model_units
    expected_face = 0 if args.tilt_deg < 0 else 1
    if not sum(forces[expected_face]) > 0 or sum(forces[1 - expected_face]) != 0:
        raise RuntimeError("passive start does not load the expected pitch contact face")

    # Read force on the settled body. During the episode capture contact counts,
    # which lets the stock pilot batch the unchanged eye exposure per craft step.
    cockpit = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      rest_gravity_mm_s2=-1000 * GRAVITY,
                      right_knee_spring_reference_rad=SPRING_REFERENCES_RAD[args.tilt_deg])
    cockpit.restore(snapshot)
    return cockpit, snapshot, dict(zip(FACES, map(sum, forces)))


def _flight(args, cockpit, snapshot, pilot, polarity):
    cockpit.restore(snapshot)
    return EmbodiedFlight(PitchBench(math.radians(args.tilt_deg)), cockpit, pilot, TARGET,
                          attitude_grating=GratingProgram(0., polarity=polarity))


def _observe(flight, steps, *, read_neural=True):
    mechanics, frames, measured = [], [], []

    def capture(_plant, _cockpit, eyes):
        frames.append((eyes.tick, *_frame_digest(eyes)))

    for _ in range(steps):
        before = flight.cockpit.observe()
        craft, after = flight.advance(induction=False, capture=capture)
        if craft.applied[1] != before.controls.pitch or after.tick - before.tick != flight.neural_ticks:
            raise RuntimeError("the plant did not receive the measured physical lever or share the body clock")
        contacts = {pair.name: pair.count for pair in after.contacts}
        mechanics.append((before.tick, after.tick, craft.applied[1], after.controls.pitch,
                          after.stick_rad[1], after.right_knee_opening_rad, *(contacts[name] for name in FACES),
                          flight.plant.pitch_rad, craft.angular_velocity[1]))
        if read_neural:
            if flight.pilot.circuit.tick != after.tick:
                raise RuntimeError("the physical cockpit and resident MaleCNS clocks differ")
            measured.append(flight.pilot.last_trace)
    arrays = {key: np.concatenate([part[key] for part in measured]) for key in measured[0]} if measured else {}
    return {**arrays, "mechanics": np.asarray(mechanics, dtype="<f8")}, frames


def _compare(live, cut, live_frames, cut_frames, tm, earliest):
    motor_end = len(MOTOR_BODIES)
    tm_end = motor_end + len(tm)
    results = {}
    for index, body in enumerate((*MOTOR_BODIES, *tm, *map(int, T5), *DESCENDING_BODIES)):
        voltage = np.abs(live["point_voltage"][:, index] - cut["point_voltage"][:, index])
        voltage_ticks = np.flatnonzero(voltage > FLOOR_MV)
        live_spikes, cut_spikes = (arm["spikes"][:, index] for arm in (live, cut))
        spike_ticks = np.flatnonzero(live_spikes != cut_spikes)
        results[str(body)] = {
            "first_voltage_difference_tick": int(voltage_ticks[0]) if voltage_ticks.size else None,
            "peak_voltage_difference_mv": float(voltage.max()),
            "first_spike_difference_tick": int(spike_ticks[0]) if spike_ticks.size else None,
            "live_spikes": int(live_spikes.sum()), "cut_spikes": int(cut_spikes.sum()),
        }
    motor_ticks = np.flatnonzero(np.any(live["spikes"][:, :motor_end] != cut["spikes"][:, :motor_end], axis=1))
    motor_tick = int(motor_ticks[0]) if motor_ticks.size else None
    compared_end = len(live["spikes"]) if motor_tick is None else motor_tick
    matched_eyes = [row for row in live_frames if row[0] <= compared_end] == [
        row for row in cut_frames if row[0] <= compared_end]
    compared_mechanics = live["mechanics"][:, 1] <= compared_end
    matched_mechanics = same_bytes(live["mechanics"][compared_mechanics], cut["mechanics"][compared_mechanics])
    t5_ticks = [results[str(body)]["first_voltage_difference_tick"] for body in T5]
    t5_observed = [tick for tick in t5_ticks if tick is not None]
    tm_end_tick = min(compared_end, min(t5_observed, default=compared_end)) + 1
    matched_tm = all(same_bytes(live[key][:tm_end_tick, motor_end:tm_end], cut[key][:tm_end_tick, motor_end:tm_end])
                     for key in ("spikes", "point_voltage", "point_synapse"))
    applied_ticks = np.flatnonzero(live["mechanics"][:, 2] != cut["mechanics"][:, 2])
    return {"eyes_equal_through_motor_difference": matched_eyes,
            "mechanics_equal_before_motor_difference": matched_mechanics,
            "tm_equal_through_first_t5_effect": matched_tm,
            "no_premature_t5_effect": all(tick >= earliest for tick in t5_observed),
            "first_motor_spike_difference_tick": motor_tick,
            "first_applied_pitch_difference_tick": int(live["mechanics"][applied_ticks[0], 0])
            if applied_ticks.size else None, "cells": results}


def run(args):
    parent, reference, tm, routes = _inputs(args)
    cockpit, body, initial_forces = _initial_body(args)
    baseline = _flight(args, cockpit, body, _SilentPilot(), 1).eyes
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    if vision.identity != parent["projector"]["vision_identity"]:
        raise ValueError("the live run must use the pinned receptor sampler")
    projector = AdaptedFlightVision(vision, baseline, baseline_scope="passive-settled live cockpit, phase 0",
                                    contrast_gain=parent["projector"]["contrast_gain"])
    projected_frames = {}
    for label, polarity in (("forward", 1), ("reverse", -1)):
        probe = _flight(args, cockpit, body, _SilentPilot(), polarity)
        if _frame_digest(probe.eyes) != _frame_digest(baseline):
            raise RuntimeError("opposing live visual arms do not start at the same physical exposure")
        _, projected_frames[label] = _observe(probe, SPLIT_STEP, read_neural=False)
        if len(projected_frames[label]) != 2 or projected_frames[label][0][1:] == projected_frames[label][1][1:]:
            raise RuntimeError("the passive physical reference does not produce a changing eye exposure")
        if not np.any(projector.project(probe.eyes)[1]):
            raise RuntimeError("changed eye exposure does not reach the pinned photoreceptor sampler")
    if projected_frames["forward"][1] == projected_frames["reverse"][1]:
        raise RuntimeError("opposing grating directions do not change the actual second exposure")
    if args.preflight:
        return {"preflight_pass": True, "tilt_deg": args.tilt_deg, "initial_contact_forces": initial_forces,
                "passive_frame_sha256": projected_frames, "projector": projector.metadata(),
                "t5_edges": len(routes), "graph_or_cuda_started": False}

    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    gpu = torch.cuda.get_device_name()
    if "RTX 3070" not in gpu or GRAPH_ID != reference["graph_sha256"]:
        raise RuntimeError("the live native pitch check requires the pinned full graph on local RTX 3070")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    graph_size = len(ctx["ids"]), len(ctx["col"])
    if graph_size != (reference["graph_objects"], reference["graph_pairs"]):
        raise RuntimeError("current graph dimensions differ from the pinned full graph")
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                 additional_ort_projections=parent["l3_ort_projections"],
                                 tm2_projections=parent["medulla_projections"], t5_projections=routes)
    del ctx
    traces, frames, comparisons = {}, {}, {}
    try:
        delay = circuit.reference.delay
        if (circuit._cuda is None or circuit.ort.config_sha256 != parent["ort_config_sha256"]
                or circuit.tm2.config_sha256 != parent["medulla_config_sha256"]
                or circuit.t5.config_sha256 != reference["t5_config_sha256"]
                or list(circuit.t5_edges) != reference["t5_edge_ids"]
                or delay != parent["declared_delay_ticks"]):
            raise RuntimeError("the live graded owners differ from the pinned CUDA reference")
        pilot = circuit.make_pilot(monitor_bodies=(*tm, *map(int, T5), *DESCENDING_BODIES))
        origin = pilot.checkpoint()
        for label, polarity in (("forward", 1), ("reverse", -1)):
            pilot.restore(origin)
            flight = _flight(args, cockpit, body, pilot, polarity)
            start = flight.checkpoint()
            earliest = flight.eye_ticks + 3 * delay + 2
            if earliest != reference["earliest_causal_t5_tick"] or flight._advance_held is None:
                raise RuntimeError("live eye exposure or held physical clock differs from the reference")
            if label == "forward":
                prefix, prefix_frames = _observe(flight, SPLIT_STEP)
                split = flight.checkpoint()
                split_tick = split.body.tick
                pending = {}
                for key in ("ort", "tm2", "t5"):
                    history = getattr(split.pilot.circuit, key).history
                    initial = getattr(origin.circuit, key).history
                    queued = np.arange(split_tick - delay, split_tick) % len(history)
                    pending[key] = int(np.count_nonzero(history[queued] != initial[queued]))
                suffix, suffix_frames = _observe(flight, WINDOW_STEPS - SPLIT_STEP)
                end_body, end_plant = cockpit.snapshot(), flight.plant.snapshot()
                flight.restore(split)
                replay, replay_frames = _observe(flight, WINDOW_STEPS - SPLIT_STEP)
                restored = (all(same_bytes(suffix[key], replay[key]) for key in suffix)
                            and suffix_frames == replay_frames and end_body == cockpit.snapshot()
                            and end_plant == flight.plant.snapshot())
                traces[label] = {key: np.concatenate((prefix[key], suffix[key])) for key in prefix}
                frames[label] = prefix_frames + suffix_frames
            else:
                traces[label], frames[label] = _observe(flight, WINDOW_STEPS)
            flight.restore(start)
            circuit.set_t5_enabled(False)
            traces[f"{label}_cut"], frames[f"{label}_cut"] = _observe(flight, WINDOW_STEPS)
            comparisons[label] = _compare(traces[label], traces[f"{label}_cut"], frames[label],
                                          frames[f"{label}_cut"], tm, earliest)
            print("Completed live/cut pair", label, flush=True)
    finally:
        circuit.close()

    observed = {str(body): any(row["cells"][str(body)]["first_voltage_difference_tick"] is not None
                               for row in comparisons.values()) for body in T5}
    compared_fields = ("eyes_equal_through_motor_difference", "mechanics_equal_before_motor_difference",
                       "tm_equal_through_first_t5_effect", "no_premature_t5_effect")
    passed = (all(observed.values()) and restored and all(pending.values())
              and all(row[field] for row in comparisons.values() for field in compared_fields))
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "traces.npz"
    np.savez_compressed(archive, **{f"{arm}_{key}": values for arm, trace in traces.items()
                                   for key, values in trace.items()})
    result = {"schema": "mukha.live-native-t5-pitch.v1", "gpu": gpu, "graph_sha256": GRAPH_ID,
              "scope": "Acute live pixels, native graded Tm to T5, stock descending and passive actuator readouts",
              "graph_objects": graph_size[0], "graph_pairs": graph_size[1], "parent_result_sha256": PARENT_SHA,
              "t5_reference_sha256": T5_REFERENCE_SHA, "anatomy_sha256": INPUT_SHA, "t5_routes": routes,
              "dt_ms": DT_S * 1000, "tilt_deg": args.tilt_deg, "window_steps": WINDOW_STEPS, "induction": False,
              "initial_contact_forces": initial_forces, "projector": projector.metadata(),
              "eye_frame_sha256": frames, "earliest_causal_t5_tick": earliest,
              "monitor_body_ids_in_order": [*MOTOR_BODIES, *tm, *map(int, T5), *DESCENDING_BODIES],
              "mechanics_columns": MECHANICS_COLUMNS, "comparisons": comparisons, "t5_causal_observed": observed,
              "motor_effect_observed": any(row["first_motor_spike_difference_tick"] is not None
                                           for row in comparisons.values()),
              "actuator_effect_observed": any(row["first_applied_pitch_difference_tick"] is not None
                                              for row in comparisons.values()),
              "split_tick": split_tick, "pending_history_entries": pending, "split_observations_bitwise": restored,
              "engineering_pass": bool(passed), "traces_sha256": sha256(archive.read_bytes()).hexdigest()}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest", "receptor-table",
                "l1-edges", "l2-edges", "slice", "cuda-toolkit-bin", "parent", "t5-reference", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--tilt-deg", type=int, choices=sorted(SPRING_REFERENCES_RAD), default=12)
    parser.add_argument("--preflight", action="store_true", help="check physical frames and pinned inputs on CPU")
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        parser.error("output already exists")
    result = run(args)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result.get("preflight_pass", result.get("engineering_pass")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
