"""Measure finite motor-only pitch correction on the passive stock stand."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit, DT_S, RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES, MOTOR_BODIES, ResidentPilot
from .right_pitch_pulse_check import PREFIX_MS, PrescribedMotorEvents, SilentProjection, _samples


ONSET_DELAY_MS = 20
SPACING_MS = 20
DRIVE_MS = 500
QUIET_MS = 500
MIN_ANGLE_REDUCTION_DEG = .01
MAX_ABS_ANGLE_DEG = 15.


class PrescribedTrain(PrescribedMotorEvents):
    def __init__(self):
        super().__init__()
        self.events = {}
        self.emitted = []

    def advance(self, tick, drive, *, induction, observe_nodes):
        result = super().advance(tick, drive, induction=induction, observe_nodes=observe_nodes)
        for event_tick, column in self.events.items():
            if tick <= event_tick < self.tick:
                result["spikes"][event_tick - tick, column] = 1
                self.emitted.append(event_tick)
        return result

    def restore(self, tick):
        super().restore(tick)
        self.emitted.clear()


def _end(flight, ticks):
    steps, remainder = divmod(ticks - flight.cockpit.observe().tick, flight.neural_ticks)
    if steps < 1 or remainder:
        raise AssertionError("the declared phase does not use whole vehicle steps")
    return _samples(flight, steps)


def _ticks(ms):
    return round(ms / (DT_S * 1000))


def _summarize(ramp, tail, reference, tilt):
    off, read = ramp[-1], tail[-1]
    angle = math.copysign(1., tilt)
    angles = [row["angle_deg"] for row in ramp + tail]
    off_drop = abs(reference["angle_deg"]) - abs(off["angle_deg"])
    late_drop = abs(reference["angle_deg"]) - abs(read["angle_deg"])
    crossings = [row["result_vehicle_tick"] for row in ramp + tail if angle * row["angle_deg"] <= 0.]
    return {
        "before_train": reference,
        "switch_off": off,
        "end_of_quiet": read,
        "absolute_angle_reduction_off_deg": off_drop,
        "absolute_angle_reduction_after_quiet_deg": late_drop,
        "minimum_abs_angle_deg": min(map(abs, angles)),
        "maximum_outward_angle_deg": max(angle * step for step in angles),
        "maximum_target_overshoot_deg": max(0., -min(angle * step for step in angles)),
        "first_target_crossing_vehicle_tick": crossings[0] if crossings else None,
        "max_abs_pitch_command": max(abs(row["applied_pitch"]) for row in ramp + tail),
        "absolute_gate": (
            min(off_drop, late_drop) >= MIN_ANGLE_REDUCTION_DEG and
            max(map(abs, angles)) <= MAX_ABS_ANGLE_DEG
        ),
    }


def _cockpit(body, assets, contact, passive_centering):
    return Cockpit(body, asset_manifest=assets, right_knee_actuation=True, stick_contact=contact,
                   neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_passive_centering=passive_centering)


def run(body, assets, *, passive_centering=False):
    # The synthetic index space preserves the stock caller's boundary. The
    # solver emits only externally scheduled events at the two anatomical IDs.
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    variants, identities = {}, {}
    for contact in (True, False):
        name = "engaged" if contact else "cut"
        actor = _cockpit(body, assets, contact, passive_centering)
        neutral = actor.snapshot()
        identities[name] = actor.model_identity
        variants[name] = {}
        for tilt, motor in ((-12, FLEXOR_BODIES[0]), (12, EXTENSOR_BODIES[0])):
            actor.restore(neutral)
            circuit = PrescribedTrain()
            pilot = ResidentPilot(circuit, ids, SilentProjection())
            flight = EmbodiedFlight(PitchBench(math.radians(tilt)), actor, pilot, (5., 3.),
                                    attitude_grating=GratingProgram(70.))
            loaded, passive_contacts = _end(flight, _ticks(PREFIX_MS))
            before, contacts_during_delay = _end(flight, _ticks(PREFIX_MS + ONSET_DELAY_MS))
            start = flight.checkpoint()
            end_tick = start.body.tick + _ticks(DRIVE_MS)
            tail_tick = end_tick + _ticks(QUIET_MS)
            schedule = list(range(start.body.tick, end_tick, _ticks(SPACING_MS)))
            arms, traces = {}, {}
            for name_arm, events in (("sham", []), ("corrective_train", schedule)):
                flight.restore(start)
                circuit.events = dict.fromkeys(events, MOTOR_BODIES.index(motor))
                ramp, drive_contacts = _end(flight, end_tick)
                tail, quiet_contacts = _end(flight, tail_tick)
                if circuit.emitted != events:
                    raise AssertionError("the physical pilot received a changed event schedule")
                traces[name_arm] = ramp + tail
                arms[name_arm] = {
                    "body_id": motor if events else None,
                    "spike_ticks": events,
                    "first_contact_during_drive_by_pair": drive_contacts,
                    "first_contact_after_drive_by_pair": quiet_contacts,
                    **_summarize(ramp, tail, before[-1], tilt),
                    "samples": traces[name_arm],
                }
            sham, trained = traces["sham"], traces["corrective_train"]
            if not contact and (any(a["applied_pitch"] or b["applied_pitch"] or
                                    a["angle_deg"] != b["angle_deg"] or
                                    a["omega_pitch_rad_s"] != b["omega_pitch_rad_s"]
                                    for a, b in zip(sham, trained)) or
                                arms["corrective_train"]["first_contact_during_drive_by_pair"] or
                                arms["corrective_train"]["first_contact_after_drive_by_pair"]):
                raise AssertionError("contact cut still delivered pitch or bench motion")
            variants[name][str(tilt)] = {
                "loaded_body_integration_sha256": sha256(start.body.integration_f64_le).hexdigest(),
                "neutral_load_end": loaded[-1],
                "neutral_load_first_contact_by_pair": passive_contacts,
                "guard_first_contact_by_pair": contacts_during_delay,
                "relative_omega_at_off_rad_s": (
                    arms["corrective_train"]["switch_off"]["omega_pitch_rad_s"] -
                    arms["sham"]["switch_off"]["omega_pitch_rad_s"]
                ),
                "relative_omega_after_quiet_rad_s": trained[-1]["omega_pitch_rad_s"] - sham[-1]["omega_pitch_rad_s"],
                "arms": arms,
            }
    verdict = "passive_centering_bidirectional_absolute_gate" if passive_centering else "stock_bidirectional_absolute_gate"
    report = {
        "scope": "prescribed finite motor event trains, real FlyMimic and PitchBench; engineering only",
        "mujoco": mujoco.__version__,
        "prior_neutral_load_ms": PREFIX_MS,
        "onset_delay_ms": ONSET_DELAY_MS,
        "spike_interval_ms": SPACING_MS,
        "drive_window_ms": DRIVE_MS,
        "quiet_window_ms": QUIET_MS,
        "neural_step_ms": DT_S * 1000,
        "vehicle_step_ms": PitchBench.dt * 1000,
        "minimum_angle_reduction_for_gate_deg": MIN_ANGLE_REDUCTION_DEG,
        "max_abs_angle_for_gate_deg": MAX_ABS_ANGLE_DEG,
        "cockpit_model_identities": identities,
        verdict: all(case["arms"]["corrective_train"]["absolute_gate"] for case in variants["engaged"].values()),
        "trials": variants,
    }
    if passive_centering:
        report["right_knee_passive_centering_stiffness"] = RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--passive-centering", action="store_true")
    args = parser.parse_args()
    output = run(args.body, args.assets, passive_centering=args.passive_centering)
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key.endswith("_absolute_gate")}))
