"""Exercise the pitch force tap with real FlyMimic and prescribed motor events."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES, MOTOR_BODIES, ResidentPilot
from .right_pitch_pulse_check import PREFIX_MS, STICK_PAIRS, SilentProjection
from .right_pitch_train_check import ONSET_DELAY_MS, SPACING_MS, PrescribedTrain, _ticks


class ObservingPilot(ResidentPilot):
    def advance(self, tick, observation, *, induction):
        self.samples.append((tick, observation.pitch_contact_normal_force_model_units))
        return super().advance(tick, observation, induction=induction)


class HeldOnlyPilot:
    def advance_held(self, *args, **kwargs):
        raise AssertionError("the construction check unexpectedly advanced the pilot")


def _load_contact(flight, face):
    def checked_step():
        previous = flight.cockpit.observe()
        start = len(flight.pilot.samples)
        _, now = flight.advance()
        expected = previous.pitch_contact_normal_force_model_units
        if flight.pilot.samples[start] != (previous.tick, expected):
            raise AssertionError("pilot did not receive the current pre-step force")
        if len(flight.pilot.samples) != start + flight.neural_ticks:
            raise AssertionError("pitch sensing incorrectly used the held pilot path")
        return now

    while flight.cockpit.observe().tick < _ticks(PREFIX_MS + ONSET_DELAY_MS):
        checked_step()
    onset = flight.cockpit.observe().tick
    for _ in range(24):
        state = checked_step()
        forces = state.pitch_contact_normal_force_model_units
        if tuple(len(row) for row in forces) != tuple(
                pair.count for pair in state.contacts if pair.name in STICK_PAIRS):
            raise AssertionError("forces disagree with current contact geometry")
        if sum(forces[face]) > 0.0 and sum(forces[1 - face]) == 0.0:
            return onset, state
    raise AssertionError("the scheduled leg events did not load the expected pitch face")


def run(body, assets):
    common = dict(asset_manifest=assets, right_knee_actuation=True, neck_reference_support=True,
                  right_knee_passive_centering=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    cockpit = Cockpit(body, pitch_contact_force_sensing=True, **common)
    cut = Cockpit(body, pitch_contact_force_sensing=True, stick_contact=False, **common)
    unread = Cockpit(body, **common)
    neutral = cockpit.snapshot()
    if unread.snapshot() != neutral:
        raise AssertionError("reading contact force changed the physical model or initial state")
    held = HeldOnlyPilot()
    EmbodiedFlight(PitchBench(0.0), unread, held, (5., 3.))
    try:
        EmbodiedFlight(PitchBench(0.0), cockpit, held, (5., 3.))
    except TypeError as error:
        if "per-tick advance method" not in str(error) or cockpit.snapshot() != neutral:
            raise
    else:
        raise AssertionError("contact sensing accepted a held-only pilot")
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    report = {}
    for tilt, motor, face in ((-12, FLEXOR_BODIES[0], 0), (12, EXTENSOR_BODIES[0], 1)):
        cockpit.restore(neutral)
        circuit = PrescribedTrain()
        begin = _ticks(PREFIX_MS + ONSET_DELAY_MS)
        circuit.events = dict.fromkeys(range(begin, begin + _ticks(120), _ticks(SPACING_MS)),
                                      MOTOR_BODIES.index(motor))
        pilot = ObservingPilot(circuit, ids, SilentProjection())
        pilot.samples = []
        flight = EmbodiedFlight(PitchBench(math.radians(tilt)), cockpit, pilot, (5., 3.))
        onset, state = _load_contact(flight, face)
        checkpoint = flight.checkpoint()
        unread.restore(checkpoint.body)
        if (unread.observe().pitch_contact_normal_force_model_units is not None or
                unread.snapshot() != checkpoint.body or cockpit.snapshot() != checkpoint.body):
            raise AssertionError("force reads modified integration or snapshot bytes")

        # Diagnostic only: put the exact same pose/velocities/actuators in the
        # mechanically identical cabin with just the named stick contacts removed.
        cut.restore(replace(checkpoint.body, model_identity=cut.model_identity, last_contact_counts=(0, 0, 0)))
        blocked = cut.observe()
        if ((blocked.tick, blocked.right_knee_rad, blocked.stick_rad) !=
                (state.tick, state.right_knee_rad, state.stick_rad) or
                blocked.pitch_contact_normal_force_model_units != ((), ()) or
                cut.snapshot().integration_f64_le != checkpoint.body.integration_f64_le):
            raise AssertionError("same-pose removal of pitch contact did not isolate the force")

        pilot.samples.clear()
        _, progressed = flight.advance()
        expected_samples = pilot.samples.copy()
        expected_body = cockpit.snapshot()
        flight.restore(checkpoint)
        if cockpit.observe().pitch_contact_normal_force_model_units != state.pitch_contact_normal_force_model_units:
            raise AssertionError("restored tick changed actual current force")
        pilot.samples.clear()
        _, resumed = flight.advance()
        if (pilot.samples != expected_samples or cockpit.snapshot() != expected_body or
                resumed.pitch_contact_normal_force_model_units != progressed.pitch_contact_normal_force_model_units):
            raise AssertionError("force or body continuation diverged after restore")
        report[str(tilt)] = {
            "first_prescribed_tick": onset, "loaded_tick": state.tick, "face": STICK_PAIRS[face],
            "engaged_forces_model_units": state.pitch_contact_normal_force_model_units,
            "same_pose_cut_forces_model_units": blocked.pitch_contact_normal_force_model_units,
            "right_knee_rad": state.right_knee_rad, "stick_rad": state.stick_rad,
            "restore_sample_count": len(expected_samples), "exact_restore": True,
        }
    return {"scope": "physical contact measurement with prescribed motor events; no neural force mapping",
            "mujoco": mujoco.__version__, "force_observation_preserves_body_identity": True,
            "held_only_pilot_rejected_at_construction": True, "trials": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.body, args.assets), indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)
