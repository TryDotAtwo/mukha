"""Extend a verified loaded right-leg twitch without re-running the CNS."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .resident_pilot import MOTOR_BODIES, ResidentPilot
from .right_pitch_pulse_check import SilentProjection
from .right_pitch_train_check import MIN_ANGLE_REDUCTION_DEG, PrescribedTrain


TRACE_SHA = "bdc326cd800cc6272fb2bd540c0b56e76772e513f1be63b0066237e0410da6df"
MOTOR = 815678
EMIT = 747
ARM_EVENTS = {"sham": (), "single": (EMIT,), "train": tuple(EMIT + 200 * i for i in range(25))}
READ = (20, 115, 215)


def rollout(flight, steps):
    cabin = flight.cockpit
    forces, commands = [], []

    def sample(body):
        forces.append([sum(face) for face in body.pitch_contact_normal_force_model_units])

    sample(cabin.observe())
    for _ in range(steps):
        body = cabin.observe()
        craft, _ = flight.advance(observe_body_step=sample)
        if craft.applied[1] != body.controls.pitch:
            raise AssertionError("The physical control was not applied at the vehicle boundary")
        commands.append((body.tick, craft.applied[1], flight.plant.pitch_rad, craft.angular_velocity[1]))
    return {"force": np.asarray(forces[:-1]), "bench": np.asarray(commands)}


def run(args):
    if sha256(args.traces.read_bytes()).hexdigest() != TRACE_SHA:
        raise ValueError("The archived full-graph trace differs")
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, 12)
    motor = PrescribedTrain()
    pilot = ResidentPilot(motor, ids, SilentProjection())
    flight = EmbodiedFlight(PitchBench(math.radians(12)), body, pilot, (5., 3.),
                            attitude_grating=GratingProgram(0., 1))
    if args.preflight:
        rollout(flight, 1)
        print("Loaded replay entry point advances the prepared contact and pilot")
        return None
    initial = flight.checkpoint()
    history = {}
    for mode, spikes in ARM_EVENTS.items():
        flight.restore(initial)
        motor.events = dict.fromkeys(spikes, MOTOR_BODIES.index(MOTOR))
        history[mode] = rollout(flight, READ[-1])
        if motor.emitted != list(spikes):
            raise AssertionError(f"Incomplete motor schedule in {mode}")
    prefix_error = {}
    with np.load(args.traces, allow_pickle=False) as reference:
        for mode, ref in (("sham", "edge_cut"), ("single", "combined")):
            prefix_error[mode] = {}
            for field, count in (("force", 1000), ("bench", READ[0])):
                got, expected = history[mode][field][:count], reference[f"{ref}_{field}"]
                if got.shape != expected.shape:
                    raise AssertionError(f"{mode} {field} shape differs from the reference")
                error = float(np.abs(got - expected).max())
                prefix_error[mode][field] = error
                if error > 1e-12:
                    raise AssertionError(f"{mode} {field} prefix max error {error} exceeds 1e-12")
    results = {}
    for mode in ("single", "train"):
        shots, base = history[mode]["bench"], history["sham"]["bench"]
        checks = []
        for end in READ:
            angle = math.degrees(base[end - 1, 2] - shots[end - 1, 2])
            checks.append({"readout_s": end * PitchBench.dt,
                           "relative_angle_reduction_deg": angle,
                           "relative_angular_velocity_rad_s": float(shots[end - 1, 3] - base[end - 1, 3]),
                           "peak_force_by_face_model_units": history[mode]["force"][:end * flight.neural_ticks].max(0).tolist(),
                           "meets_past_diagnostic_reduction_threshold": angle >= MIN_ANGLE_REDUCTION_DEG})
        results[mode] = checks
    output_trace = args.output / "loaded_motor_replay_traces.npz"
    np.savez_compressed(output_trace, **{f"{mode}_{field}": arr for mode, rows in history.items()
                                        for field, arr in rows.items()})
    return {"scope": "Motor-output substitution on the same loaded bench with the stock actuator transform.",
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "parent_trace_sha256": TRACE_SHA,
            "mujoco": mujoco.__version__, "motor_body": MOTOR, "schedules_at_100us": ARM_EVENTS,
            "prefix_error_absolute": prefix_error, "past_diagnostic_reduction_threshold_deg": MIN_ANGLE_REDUCTION_DEG,
            "readouts": results, "trace_sha256": sha256(output_trace.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "asset-manifest", "traces", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = run(args)
    if result is not None:
        with (args.output / "loaded_motor_replay_result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
