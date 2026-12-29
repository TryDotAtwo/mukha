"""Prepare and verify a mechanically loaded, unactuated FlyMimic pitch fork."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit, DT_S, MotorActivation, RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS
from .diagnostic import rotation
from .embodied import EmbodiedFlight
from .pitch_bench import PitchBench
from .plant import GRAVITY


SETTLE_TICKS = 5000
STEPS = 20
FACES = ("foreleg_stick_contact", "foreleg_stick_back_contact")
# Replace the archived muscular torque at first contact by the same spring
# torque increment, once, at model creation. These are diagnostic loads.
ARCHIVED_SIGNED_ACTIVATION = {-12: -0.44429954207503564, 12: 0.3157127129505442}
SPRING_REFERENCES_RAD = {
    tilt: 0.012 * activation / RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS
    for tilt, activation in ARCHIVED_SIGNED_ACTIVATION.items()
}


def _cockpit(body, asset_manifest, spring_reference_rad, *, stick_gap_mm=0.01, pitch_fork_offset_mm=0., throttle_damping='stock', throttle_axis='longitudinal',
             right_knee_model='torque', stick_contact=True, muscle_step='native', t1_passive='source',
             throttle_balance='single', throttle_contact=True):
    return Cockpit(body, asset_manifest=asset_manifest, right_knee_actuation=True,
                   throttle_balance=throttle_balance, throttle_contact=throttle_contact,
                   right_knee_passive_centering=right_knee_model == 'torque',
                   right_knee_model=right_knee_model, muscle_step=muscle_step, t1_passive=t1_passive, stick_contact=stick_contact,
                   neck_reference_support=True, right_knee_sensing=True,
                   pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_spring_reference_rad=spring_reference_rad, stick_gap_mm=stick_gap_mm,
                   pitch_fork_offset_mm=pitch_fork_offset_mm, throttle_damping=throttle_damping, throttle_axis=throttle_axis)


def prepare_passive_pitch_start(body, asset_manifest, tilt_deg, *, spring_reference_rad=None, stick_gap_mm=0.01,
                                pitch_fork_offset_mm=0., throttle_damping='stock', throttle_axis='longitudinal',
                                right_knee_model='torque', stick_contact=True, muscle_step='native', t1_passive='source',
                                on_settle=None, throttle_balance='single', throttle_contact=True):
    """Return tick-zero body settled under the gravity of a bench at tilt_deg."""
    if spring_reference_rad is None:
        # The legacy diagnostic preload is specific to the torque model.
        spring_reference_rad = (SPRING_REFERENCES_RAD[tilt_deg] if right_knee_model=='torque'
                                else 0.)
    bench = PitchBench(math.radians(tilt_deg))
    gravity = rotation(bench.state().quaternion).T @ (0.0, 0.0, -1000 * GRAVITY)
    cockpit = _cockpit(body, asset_manifest, spring_reference_rad, stick_gap_mm=stick_gap_mm,
                       pitch_fork_offset_mm=pitch_fork_offset_mm, throttle_damping=throttle_damping,
                       throttle_balance=throttle_balance, throttle_contact=throttle_contact,
                       throttle_axis=throttle_axis, right_knee_model=right_knee_model, muscle_step=muscle_step, t1_passive=t1_passive, stick_contact=stick_contact)
    motors = MotorActivation()
    if on_settle is not None:
        on_settle(cockpit,cockpit.observe())
    for _ in range(SETTLE_TICKS):
        pose=cockpit.step(motors, effective_gravity_mm_s2=gravity)
        if on_settle is not None:
            on_settle(cockpit,pose)
    settled = cockpit.snapshot()
    integration = np.frombuffer(settled.integration_f64_le, dtype="<f8").copy()
    # Preserve the settled configuration, velocity and solver warm start.
    # The independent fixed-pivot checkpoint starts with its own tick at zero.
    integration[0] = 0.0
    cockpit.restore(replace(settled, tick=0, integration_f64_le=integration.tobytes()))
    return cockpit


class _SilentPilot:
    def advance(self, tick, observation, *, induction):
        if induction:
            raise ValueError("the passive contact check requires induction off")
        return MotorActivation()

    def checkpoint(self):
        return None

    def restore(self, state):
        if state is not None:
            raise ValueError("the passive pilot has no restorable state")


def _flight(tilt_deg, cockpit):
    return EmbodiedFlight(PitchBench(math.radians(tilt_deg)), cockpit, _SilentPilot(), (5., 3.))


def _sample(state):
    forces = state.pitch_contact_normal_force_model_units
    counts = {contact.name: contact.count for contact in state.contacts}
    if tuple(map(len, forces)) != tuple(counts[name] for name in FACES):
        raise RuntimeError("measured normal forces do not match native contact counts")
    return (state.tick, state.right_knee_opening_rad, state.stick_rad[1], state.controls.pitch,
            *map(sum, forces))


def _advance(flight, steps):
    body_rows, vehicle_rows = [], []

    def collect(body):
        body_rows.append(_sample(body))

    for _ in range(steps):
        start = flight.cockpit.observe()
        craft, _ = flight.advance(observe_body_step=collect)
        if craft.applied[1] != start.controls.pitch:
            raise RuntimeError("the pitch bench did not use the measured mechanical lever position")
        vehicle_rows.append((craft.tick, craft.applied[1], flight.plant.pitch_rad, craft.angular_velocity[1]))
    return tuple(np.asarray(rows, dtype="<f8") for rows in (body_rows, vehicle_rows))


def _exact_terminal(left, right):
    def bench_bytes(checkpoint):
        state = checkpoint.plant
        values = (*state["applied"], state["pitch_rad"], state["velocity"],
                  *checkpoint.effective_gravity_mm_s2)
        return np.asarray(values, dtype="<f8").tobytes()

    return (left.body == right.body
            and left.eyes.tick == right.eyes.tick
            and left.eyes.left_rgb.tobytes() == right.eyes.left_rgb.tobytes()
            and left.eyes.right_rgb.tobytes() == right.eyes.right_rgb.tobytes()
            and bench_bytes(left) == bench_bytes(right)
            and left.plant["tick"] == right.plant["tick"])


def _arm(body, asset_manifest, tilt, face):
    cockpit = prepare_passive_pitch_start(body, asset_manifest, tilt)
    prepared = cockpit.snapshot()
    flight = _flight(tilt, cockpit)
    initial = _sample(cockpit.observe())
    before, _ = _advance(flight, STEPS // 2)
    split = flight.checkpoint()
    suffix = _advance(flight, STEPS // 2)
    terminal = flight.checkpoint()

    fresh = _cockpit(body, asset_manifest, SPRING_REFERENCES_RAD[tilt])
    # The optics mounts their reference at the starting eye poses. Rebuild
    # the same layout from the prepared origin before loading the time split.
    fresh.restore(prepared)
    resumed = _flight(tilt, fresh)
    resumed.restore(split)
    repeated_suffix = _advance(resumed, STEPS // 2)
    exact = (all(left.tobytes() == right.tobytes() for left, right in zip(suffix, repeated_suffix, strict=True))
             and _exact_terminal(terminal, resumed.checkpoint()))

    history = np.vstack((initial, before, suffix[0]))
    force, opposite = history[:, 4 + face], history[:, 5 - face]
    released = history[force <= 0.0, 0]
    opposed = history[opposite > 0.0, 0]
    return {
        "tilt_deg": tilt, "expected_face": FACES[face], "spring_reference_rad": SPRING_REFERENCES_RAD[tilt],
        "checkpoint_tick": split.body.tick, "terminal_tick": terminal.body.tick,
        "terminal_integration_sha256": sha256(terminal.body.integration_f64_le).hexdigest(),
        "cockpit_identity": cockpit.model_identity, "exact_fresh_restore": exact,
        "expected_force_start_min_max_end_model_units": tuple(map(float, (force[0], force.min(), force.max(), force[-1]))),
        "first_release_tick": int(released[0]) if released.size else None,
        "expected_compressive_ticks": int(np.count_nonzero(force[1:] > 0.0)),
        "first_opposite_face_tick": int(opposed[0]) if opposed.size else None,
        "opposite_peak_force_model_units": float(opposite.max()),
        "knee_opening_start_rad": initial[1], "knee_opening_max_absolute_drift_rad": float(abs(history[:, 1] - initial[1]).max()),
        "lever_angle_start_rad": initial[2], "lever_angle_max_absolute_drift_rad": float(abs(history[:, 2] - initial[2]).max()),
        "lever_command_start_end": (initial[3], float(history[-1, 3])),
        "vehicle_pitch_drift_deg": math.degrees(terminal.plant["pitch_rad"]) - tilt,
        "passed": bool(exact and not released.size and not opposed.size),
    }


def run(body, asset_manifest):
    arms = [_arm(body, asset_manifest, -12, 0), _arm(body, asset_manifest, 12, 1)]
    return {"scope": "mechanical contact and restore with zero pilot commands", "mujoco": mujoco.__version__,
            "dt_s": DT_S, "settle_ticks": SETTLE_TICKS, "duration_s": STEPS * PitchBench.dt,
            "arms": arms, "passed": all(arm["passed"] for arm in arms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
