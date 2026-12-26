"""Forward one prescribed tibial spike through the stock physical pitch path."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit, DT_S
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES, MOTOR_BODIES, MUSCLE_DECAY
from .resident_pilot import ResidentPilot, SPIKE_ACTIVATION


PREFIX_MS = 500
EVENT_MS = 20
READ_MS = 100
STICK_PAIRS = ("foreleg_stick_contact", "foreleg_stick_back_contact")
ARMS = {"sham": None, "extensor": EXTENSOR_BODIES[0], "flexor": FLEXOR_BODIES[0]}


class PrescribedMotorEvents:
    """Replace the neural solver only. Motor decoding and integration are unchanged."""

    def __init__(self):
        self.tick = 0
        self.event = None

    def advance(self, tick, drive, *, induction, observe_nodes):
        if tick != self.tick or induction:
            raise AssertionError("diagnostic ran under the wrong clock or mode")
        spikes = np.zeros((len(drive), len(observe_nodes)), dtype=np.uint8)
        self.tick += len(drive)
        if self.event is not None:
            event_tick, column = self.event
            if tick <= event_tick < self.tick:
                spikes[event_tick - tick, column] = 1
        return {"spikes": spikes}

    def checkpoint(self):
        return self.tick

    def restore(self, tick):
        self.tick = tick


class SilentProjection:
    def project(self, eyes):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)


def _ms(tick):
    return tick * (DT_S * 1000)


def _samples(flight, steps):
    contacts = {}
    samples = []

    def read_contact(state):
        for pair in state.step_contacts:
            if pair.name in STICK_PAIRS and pair.count:
                contacts.setdefault(pair.name, state.tick)

    for _ in range(steps):
        source = flight.cockpit.observe()
        craft, body = flight.advance(observe_body_step=read_contact)
        if craft.applied[1:] != (source.controls.pitch, 0., 0.):
            raise AssertionError("bench did not take its held physical command")
        samples.append({
            "command_sample_body_tick": source.tick,
            "result_vehicle_tick": craft.tick,
            "applied_pitch": craft.applied[1],
            "knee_rad": body.right_knee_rad,
            "angle_deg": math.degrees(flight.plant.pitch_rad),
            "omega_pitch_rad_s": craft.angular_velocity[1],
        })
    return samples, contacts


def _clearances(cockpit):
    model, state = cockpit.model, cockpit.render_data()
    joint = model.joint("joint_RFTibia_pitch").id
    q_index = model.jnt_qposadr[joint]
    q0 = float(state.qpos[q_index])
    geometry = [
        (label, model.geom(first).id, model.geom(second).id)
        for label, first, second in cockpit._pairs if label in STICK_PAIRS
    ]
    offsets = {}
    for offset in (0., -.02, -.01, -.005, .005, .01, .02):
        state.qpos[q_index] = q0 + offset
        mujoco.mj_forward(model, state)
        offsets[str(offset)] = {
            label: mujoco.mj_geomDistance(model, state, a, b, 100., None) for label, a, b in geometry
        }
    return {"neutral_knee_rad": q0, "knee_range_rad": model.jnt_range[joint].tolist(),
            "signed_clearance_mm": offsets}


def _replay(flight, prepared):
    trace, report = {}, {}
    event_tick = prepared.body.tick + round(EVENT_MS / (DT_S * 1000))
    for label, body_id in ARMS.items():
        flight.restore(prepared)
        circuit = flight.pilot.circuit
        circuit.event = None if body_id is None else (event_tick, MOTOR_BODIES.index(body_id))
        samples, first = _samples(flight, round(READ_MS / (flight.plant.dt * 1000)))
        trace[label] = samples
        shut = trace["sham"]
        compared = [step["applied_pitch"] - baseline["applied_pitch"] for step, baseline in zip(samples, shut)]
        onset = next((i for i, delta in enumerate(compared) if abs(delta) > 1e-9), None)
        report[label] = {
            "spike_body": body_id, "spike_neural_tick": event_tick if body_id is not None else None,
            "first_contact_body_tick_by_pair": first,
            "first_changed_command_sample_body_tick": samples[onset]["command_sample_body_tick"]
            if onset is not None else None,
            "first_changed_command_result_vehicle_tick": samples[onset]["result_vehicle_tick"]
            if onset is not None else None,
            "pitch_delta_min_max": [min(compared), max(compared)],
            "omega_delta_at_read_rad_s": samples[-1]["omega_pitch_rad_s"] - shut[-1]["omega_pitch_rad_s"],
            "samples": samples,
        }
    return report


def run(body, assets):
    # Synthetic index space allocates the usual solver boundary. Only the six
    # recorded motor IDs are real anatomical identities in this fixture.
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    variants, metadata = {}, {}
    for cut in (False, True):
        contact = "cut" if cut else "engaged"
        actor = Cockpit(body, asset_manifest=assets, right_knee_actuation=True, stick_contact=not cut,
                        neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY)
        variants[contact] = {}
        neutral = actor.snapshot()
        metadata[contact] = actor.model_identity
        if not cut:
            clearances = _clearances(actor)
        for tilt in (-12, 12):
            actor.restore(neutral)
            circuit = PrescribedMotorEvents()
            pilot = ResidentPilot(circuit, ids, SilentProjection())
            flight = EmbodiedFlight(PitchBench(math.radians(tilt)), actor, pilot, (5., 3.),
                                    attitude_grating=GratingProgram(70.))
            initial = flight.checkpoint()
            at_start = _replay(flight, initial)
            flight.restore(initial)
            circuit.event = None
            prefix, contacts = _samples(flight, round(PREFIX_MS / (flight.plant.dt * 1000)))
            prepared = flight.checkpoint()
            final_window = prefix[-round(READ_MS / (flight.plant.dt * 1000)):]
            knee = [row["knee_rad"] for row in final_window]
            variants[contact][str(tilt)] = {
                "initial_body_integration_sha256": sha256(initial.body.integration_f64_le).hexdigest(),
                "loaded_body_integration_sha256": sha256(prepared.body.integration_f64_le).hexdigest(),
                "neutral_loading": {
                    "end_body_tick": prepared.body.tick,
                    "duration_ms": _ms(prepared.body.tick),
                    "first_contact_body_tick_by_pair": contacts,
                    "final_angle_deg": prefix[-1]["angle_deg"],
                    "final_omega_rad_s": prefix[-1]["omega_pitch_rad_s"],
                    "final_100ms_knee_rad": [min(knee), max(knee)],
                    "final_100ms_peak_abs_pitch": max(abs(row["applied_pitch"]) for row in final_window),
                },
                "angle_at_start": at_start,
                "after_neutral_loading": _replay(flight, prepared),
            }
    if any(row["pitch_delta_min_max"] != [0., 0.] or row["omega_delta_at_read_rad_s"] != 0.
           or row["first_contact_body_tick_by_pair"]
           for trial in variants["cut"].values()
           for prefix in ("angle_at_start", "after_neutral_loading")
           for row in trial[prefix].values()):
        raise AssertionError("cut family unexpectedly transmitted leg force to the bench")
    return {
        "scope": "one prescribed motor event and real pitch mechanics; no native graph or inference",
        "mujoco": mujoco.__version__,
        "cockpit_models": metadata,
        "neural_step_ms": DT_S * 1000,
        "vehicle_step_ms": PitchBench.dt * 1000,
        "event_ms_from_branch_start": EVENT_MS,
        "read_ms_from_branch_start": READ_MS,
        "clock": {
            "spike_neural_tick": "activation consumed in the step beginning on this tick",
            "contact_body_tick": "completed body tick whose step contacts contain the named pair",
            "command_sample_body_tick": "start of vehicle step; command is held over that step",
            "result_vehicle_tick": "completed vehicle tick reporting its held command and angular velocity",
        },
        "single_spike_activation": SPIKE_ACTIVATION,
        "activation_decay_per_tick": MUSCLE_DECAY,
        "static_q_offsets": clearances,
        "trials": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
