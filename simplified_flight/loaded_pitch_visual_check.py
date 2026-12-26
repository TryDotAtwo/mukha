"""Observe the full MaleCNS visual response from common, preloaded pitch starts."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .pitch_bench import PitchBench
from .pitch_contact_force_check import ObservingPilot, _load_contact
from .plant import GRAVITY
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES, MOTOR_BODIES, RIGHT_KNEE_AFFERENT_BODY, RightKneeInput
from .resident_pitch_check import CpuCircuit
from .resident_visual_motion import DNOVS2_RIGHT, ResidentVisualMotionPilot
from .resident_visual_motion_check import NoDirectPointDrive
from .right_pitch_pulse_check import PREFIX_MS, STICK_PAIRS
from .right_pitch_train_check import ONSET_DELAY_MS, SPACING_MS, PrescribedTrain, _ticks
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


READOUTS = (*MOTOR_BODIES, DNOVS2_RIGHT, RIGHT_KNEE_AFFERENT_BODY, 902476, 800549, 802951)
STEPS = 20
SERIES_START_MS = PREFIX_MS + ONSET_DELAY_MS
ARMS = (("moving", 1, True), ("vision_cut", 1, False), ("stationary", 0, True))


def force_totals(forces):
    return tuple(sum(face) for face in forces)


def load_body(args, ids, tilt, motor, face):
    body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                   right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                   pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    reference = body.observe().right_knee_opening_rad
    driven = PrescribedTrain()
    begin = _ticks(SERIES_START_MS)
    driven.events = dict.fromkeys(range(begin, begin + _ticks(120), _ticks(SPACING_MS)), MOTOR_BODIES.index(motor))
    pilot = ObservingPilot(driven, ids, NoDirectPointDrive())
    pilot.samples = []
    prep = EmbodiedFlight(PitchBench(math.radians(tilt)), body, pilot, (5., 3.))
    _, loaded = _load_contact(prep, face)
    origin = prep.checkpoint()
    # The diagnosed motor train is over. Begin a new episode from this loaded
    # physical state and a freshly exposed frame. Keep the stored integration
    # state, gravity and muscle activation, resetting only the episode clocks.
    integration = np.frombuffer(origin.body.integration_f64_le, dtype="<f8").copy()
    integration[0] = 0.
    initial = replace(origin.body, tick=0, integration_f64_le=integration.tobytes())
    plant = dict(origin.plant, tick=0)
    reset = body.restore(initial)
    if (reset.pitch_contact_normal_force_model_units != loaded.pitch_contact_normal_force_model_units
            or sum(reset.pitch_contact_normal_force_model_units[face]) <= 0.):
        raise RuntimeError("loading did not preserve upright force at the start of the visual probe")
    provenance = {"scheduled_motor_body": motor, "logged_prefix_emit_ticks": driven.emitted,
                  "loaded_prefix_tick": loaded.tick, "loaded_face": STICK_PAIRS[face],
                  "force_model_units": force_totals(reset.pitch_contact_normal_force_model_units),
                  "initial_knee_opening_rad": reset.right_knee_opening_rad, "plant": plant,
                  "activation": origin.pilot.activation, "body_sha256": sha256(initial.integration_f64_le).hexdigest()}
    return body, initial, plant, origin, reference, provenance


class ForceTracePilot(ResidentVisualMotionPilot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []

    def advance(self, tick, observation, *, induction):
        vs_in = self.detector.voltage_mv
        output = super().advance(tick, observation, induction=induction)
        self.rows.append((self.last_trace["spikes"][0], self.last_trace["point_voltage"][0], vs_in,
                          observation.right_knee_opening_rad,
                          force_totals(observation.pitch_contact_normal_force_model_units),
                          (output.rf_tibia_extensor, output.rf_tibia_flexor)))
        return output


def record(flight, steps, *, capture=None, temperature_c=25., after_step=None):
    physical, eyes = [], []
    pilot = flight.pilot
    pilot.rows.clear()

    def exposure(_plant, _body, frame):
        eyes.append(sha256(frame.right_rgb.tobytes()).hexdigest())
        if capture is not None:
            capture(_plant, _body, frame)

    for _ in range(steps):
        start = flight.cockpit.observe()
        craft, _ = flight.advance(capture=exposure, temperature_c=temperature_c)
        if craft.applied[1] != start.controls.pitch:
            raise RuntimeError("the rocket did not use the captured passive command")
        physical.append((start.tick, start.controls.pitch, flight.plant.pitch_rad, craft.angular_velocity[1]))
        if after_step is not None:
            after_step(physical[-1])
    fields = ("spikes", "point_voltage", "vs_used", "opening", "force", "activation")
    traces = {field: np.asarray(values) for field, values in zip(fields, zip(*pilot.rows), strict=True)}
    traces["bench"] = np.asarray(physical)
    traces["right_eye_sha256"] = np.asarray(eyes, dtype="S64")
    return traces


def first_delta(left, right, eps=0.):
    if left.shape != right.shape:
        raise ValueError("comparison clocks differ")
    differs = np.abs(left.astype(float) - right.astype(float)) > eps
    if differs.ndim > 1:
        differs = np.any(differs, axis=tuple(range(1, differs.ndim)))
    hits = np.flatnonzero(differs)
    return int(hits[0]) if len(hits) else None


def metrics(rows, face):
    onset = np.flatnonzero(rows["force"][:, face] <= 1e-12)
    return {"initial_face_contact_first_lost_tick": int(onset[0]) if len(onset) else None,
            "nonzero_contact_ticks_by_face": (rows["force"] > 1e-12).sum(axis=0).tolist(),
            "dn_spike_ticks": np.flatnonzero(rows["spikes"][:, len(MOTOR_BODIES)]).tolist(),
            "motor_spikes": rows["spikes"][:, :len(MOTOR_BODIES)].sum(axis=0).tolist(),
            "peak_force_by_face": rows["force"].max(axis=0).tolist(),
            "final_pitch_deg": math.degrees(rows["bench"][-1, 2])}


def contrast(active, control):
    first_motor = first_delta(active["spikes"][:, :len(MOTOR_BODIES)], control["spikes"][:, :len(MOTOR_BODIES)])
    first_force = first_delta(active["force"], control["force"], 1e-12)
    first_plant_step = first_delta(active["bench"][:, 1], control["bench"][:, 1], 1e-12)
    return {"initial_eye_frame_equal": bool(active["right_eye_sha256"][0] == control["right_eye_sha256"][0]),
            "first_differing_visual_sample_tick": first_delta(active["vs_used"], control["vs_used"], 1e-10),
            "first_dn_voltage_delta_tick": first_delta(active["point_voltage"][:, len(MOTOR_BODIES)],
                                                        control["point_voltage"][:, len(MOTOR_BODIES)], 1e-10),
            "first_differing_motor_spike_tick": first_motor, "first_differing_force_tick": first_force,
            "first_differing_applied_stick_tick": int(active["bench"][first_plant_step, 0])
            if first_plant_step is not None else None}


def run(args):
    clock = time.monotonic()
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    if args.preflight:
        ids = np.load(args.graph_dir / "body_ids.npy", mmap_mode="r")
    else:
        from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        ids = ctx["ids"]
        owner = CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library, sparse_point_route=True)
        del ctx
        common_cns = owner.checkpoint()

    traces, runs = {}, {}
    for tilt, motor, face in ((-12, FLEXOR_BODIES[0], 0), (12, EXTENSOR_BODIES[0], 1)):
        body, initial, saved_plant, loaded, neutral_opening, provenance = load_body(args, ids, tilt, motor, face)
        if args.preflight:
            print(json.dumps({"tilt": tilt, "loaded_physical_start": provenance}, allow_nan=False), flush=True)
            continue
        traces[f"{tilt}_loaded_integration"] = np.frombuffer(initial.integration_f64_le, dtype="<f8")
        initial_frame, comparisons, control_rows = None, {}, {}
        runs[str(tilt)] = {"start": provenance, "arms": comparisons}
        for name, polarity, coupled in ARMS:
            owner.restore(common_cns)
            body.restore(initial)
            bench = PitchBench(saved_plant["pitch_rad"])
            bench.restore(saved_plant)
            pilot = ForceTracePilot(owner, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                    coupling_enabled=coupled, monitor_bodies=READOUTS[len(MOTOR_BODIES) + 1:],
                                    right_knee=RightKneeInput(neutral_opening, 2.))
            pilot.activation = loaded.pilot.activation
            flight = EmbodiedFlight(bench, body, pilot, (5., 3.), attitude_grating=GratingProgram(0., polarity))
            if initial_frame is None:
                initial_frame = flight.eyes.right_rgb
            elif not np.array_equal(flight.eyes.right_rgb, initial_frame):
                raise ValueError("optical intervention changed the initial physical exposure")
            rows = record(flight, STEPS)
            if rows["force"][0, face] <= 0.:
                raise ValueError("force was absent in the first per-tick pilot observation")
            control_rows[name] = rows
            comparisons[name] = metrics(rows, face)
            traces.update({f"{tilt}_{name}_{field}": values for field, values in rows.items()})
            print(tilt, name, comparisons[name], flush=True)
        runs[str(tilt)]["contrasts"] = {name: contrast(control_rows["moving"], control_rows[name])
                                        for name in ("vision_cut", "stationary")}

    if args.preflight:
        return
    from .live_optical_lesson_smoke import run_lesson_smoke
    owner.restore(common_cns)
    lesson = run_lesson_smoke(args, ids, owner, rays, population)
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output / "loaded_pitch_traces.npz"
    np.savez_compressed(trace, **traces)
    result = {"scope": "Same-pose physical preloads with live full MaleCNS and same-tilt optical controls; "
              "the standardized preparatory muscle train stops before the live brain. Force remains readout-only.",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25_587_572,
              "visual_parent_sha256": visual_parent, "traces_sha256": sha256(trace.read_bytes()).hexdigest(),
              "readouts": READOUTS, "runs": runs, "lesson_wiring_only": lesson, "wall_s": time.monotonic() - clock}
    (args.output / "loaded_pitch_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
