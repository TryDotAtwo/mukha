"""Replay physical actuator probes on the cockpit and sample its eye images."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, MotorActivation
from .diagnostic import rotation
from .embodied import EmbodiedFlight
from .mission import TARGETS
from .optics import CockpitOptics
from .plant import GRAVITY, RocketPlant


def probe(body, activations, gravity):
    contacts = np.zeros(2, dtype=int)
    peaks = np.zeros(4)
    for motors, right in activations:
        if right is None:
            state = body.step(motors, effective_gravity_mm_s2=gravity)
        else:
            state = body.diagnostic_step(motors, right_foreleg=right,
                                         effective_gravity_mm_s2=gravity)
        contacts += [pair.count for pair in state.step_contacts]
        peaks = np.maximum(peaks, np.abs((state.throttle_mm, *state.stick_rad)))
    return {"contact_samples": contacts.tolist(), "peak_abs_travel": peaks.tolist()}


class ActuatorPulse:
    """Fixed motor probe used to distinguish connected and cut contact paths."""

    def advance(self, tick, observation, *, induction):
        if induction or observation.eyes.tick > tick:
            raise ValueError("invalid probe mode or exposure clock")
        return MotorActivation(lf_tibia_extensor=float(200 <= tick < 600))

    def checkpoint(self):
        return None

    def restore(self, state):
        if state is not None:
            raise ValueError("invalid deterministic probe checkpoint")


def check_wiring(source, asset_manifest, *, throttle_balance='single'):
    traces = {}
    config = dict(asset_manifest=asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                  throttle_balance=throttle_balance)
    for contact in (True, False):
        body = Cockpit(source, throttle_contact=contact, **config)
        flight = EmbodiedFlight(RocketPlant(), body, ActuatorPulse(), TARGETS["left"])
        replay = None
        trace = []
        for index in range(20):
            if contact and index == 10:
                state = flight.checkpoint()
                replay_body = Cockpit(source, **config)
                replay = EmbodiedFlight(RocketPlant(), replay_body, ActuatorPulse(), TARGETS["left"])
                replay.restore(state)
            before = body.observe().controls
            craft, cockpit = flight.advance()
            if craft.applied != (before.throttle, before.pitch, before.yaw, before.roll):
                raise RuntimeError("plant did not receive the physical cockpit command")
            if replay is not None and replay.advance() != (craft, cockpit):
                raise RuntimeError("joined clock/plant/cockpit restart diverged")
            trace.append({"tick": craft.tick, "applied": craft.applied, "thrust_n": craft.thrust})
        traces["connected" if contact else "cut"] = trace
    advanced = any(row["thrust_n"] > 0 for row in traces["connected"])
    neutral = all(row["thrust_n"] == 0 and row["applied"][0] == 0 for row in traces["cut"])
    return {"throttle_actuated_plant": advanced and neutral,
            "combined_restore_ticks": 10, "traces": traces}


def check(source, asset_manifest, frame_output=None):
    neutral = MotorActivation()
    throttle_pulse = MotorActivation(lf_tibia_extensor=1.0)
    gravity = 0.0
    config = dict(asset_manifest=asset_manifest, rest_gravity_mm_s2=gravity)
    throttle_trials = {}
    for label, contact, pulse in (("engaged", True, True), ("cut", False, True),
                                   ("no_pulse", True, False)):
        body = Cockpit(source, throttle_contact=contact, **config)
        commands = [(throttle_pulse if pulse and 200 <= tick < 600 else neutral, None)
                    for tick in range(1000)]
        throttle_trials[label] = probe(body, commands, gravity)

    body = Cockpit(source, **config)
    initial = body.observe()
    yaw = MotorActivation(neck_yaw=.5)
    pitch = MotorActivation(neck_pitch=-.5)
    for _ in range(400):
        body.step(yaw, effective_gravity_mm_s2=gravity)
    yaw_state = body.observe()
    saved = body.snapshot()
    other = Cockpit(source, **config)
    other.restore(saved)
    for _ in range(400):
        state = body.step(pitch, effective_gravity_mm_s2=gravity)
        if other.step(pitch, effective_gravity_mm_s2=gravity) != state:
            raise RuntimeError(f"cockpit restore diverged at {state.tick}")
    turned = body.observe()
    other.restore(saved)
    for _ in range(400):
        passive = other.step(neutral, effective_gravity_mm_s2=gravity)

    craft = RocketPlant().state()
    scene = CockpitOptics(np.mean([initial.left_eye.position_mm, initial.right_eye.position_mm], axis=0))

    def sample(eye, target, plant_state=craft):
        return scene.frame(craft=plant_state, craft_rotation=rotation(plant_state.quaternion),
                           target_xy=TARGETS[target], eye_origin_mm=eye.position_mm,
                           eye_rotation=eye.rotation)

    left = sample(initial.left_eye, "left")
    right = sample(initial.right_eye, "left")
    opposite_pad = sample(initial.left_eye, "right")
    turned_frame = sample(turned.left_eye, "left")
    climbed_frame = sample(initial.left_eye, "left", replace(craft, foot_clearance=6.0))
    differences = {
        "head_rotation_pixels": int(np.any(left != turned_frame, axis=-1).sum()),
        "left_right_eye_pixels": int(np.any(left != right, axis=-1).sum()),
        "target_switch_pixels": int(np.any(left != opposite_pad, axis=-1).sum()),
        "height_gauge_pixels": int(np.any(left != climbed_frame, axis=-1).sum()),
    }
    if frame_output:
        from PIL import Image

        Image.fromarray(np.uint8(np.clip(np.concatenate((left, turned_frame), axis=0), 0, 1)
                                 ** (1.0 / 2.2) * 255)).save(frame_output)

    stick = {}
    for contact in (True, False):
        body = Cockpit(source, stick_contact=contact, right_foreleg_diagnostics=True, **config)
        reset = body.snapshot()
        for axis in range(3):
            for direction in (-1, 1):
                body.restore(reset)
                trial = tuple(float(direction) if index == axis else 0.0 for index in range(3))
                commands = [(neutral, trial if 200 <= tick < 600 else (0.0, 0.0, 0.0))
                            for tick in range(1000)]
                stick[f"{'engaged' if contact else 'cut'}_{axis}_{direction}"] = probe(
                    body, commands, gravity)

    engaged = throttle_trials["engaged"]
    cut = throttle_trials["cut"]
    stick_peaks = np.max([trial["peak_abs_travel"][1:] for key, trial in stick.items()
                          if key.startswith("engaged") and trial["contact_samples"][1] > 0]
                         or [[0.0] * 3], axis=0)
    stick_cut = all(trial["contact_samples"][1] == 0 and
                    max(trial["peak_abs_travel"][1:]) < 1e-12
                    for key, trial in stick.items() if key.startswith("cut"))
    checks = {
        "throttle_contact_causal": (engaged["contact_samples"][0] > 0 and
                                    engaged["peak_abs_travel"][0] > 1e-3 and
                                    cut["peak_abs_travel"][0] < 1e-12 and
                                    cut["contact_samples"][0] == 0 and
                                    throttle_trials["no_pulse"]["peak_abs_travel"][0] < 1e-12),
        "neck_motion": yaw_state.neck_rad[0] - initial.neck_rad[0] > .001
                       and turned.neck_rad[1] - passive.neck_rad[1] < -.001,
        "physical_eye_scene": all(count > 0 for count in differences.values()),
        "stick_cut_is_neutral": stick_cut,
        "stick_axes_moved": bool(np.all(stick_peaks > 1e-3)),
    }
    wiring = check_wiring(source, asset_manifest)
    checks["throttle_actuated_plant"] = wiring["throttle_actuated_plant"]
    return {"mode": "diagnostic_actuator_probes", "checks": checks,
            "throttle_trials": throttle_trials, "stick_trials": stick,
            "stick_peak_by_axis_rad": stick_peaks.tolist(), "eye_pixel_differences": differences,
            "neck_yaw_rad": yaw_state.neck_rad[0], "neck_pitch_rad": turned.neck_rad[1],
            "neck_pitch_without_pulse_rad": passive.neck_rad[1],
            "exact_cockpit_restore_ticks": 400, "wired_vehicle": wiring}


def capture_probe(source, asset_manifest, output):
    from .capture import FlightRecorder

    body = Cockpit(source, asset_manifest=asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY)
    flight = EmbodiedFlight(RocketPlant(), body, ActuatorPulse(), TARGETS["left"])
    recorder = FlightRecorder(output, target_xy=flight.target_xy, optics=flight.optics,
                              label="DIAGNOSTIC | Open-loop throttle contact probe")
    for _ in range(40):
        flight.advance(capture=recorder.capture)
    return recorder.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--asset-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--record-dir", type=Path)
    args = parser.parse_args()
    result = check(args.source, args.asset_manifest, args.frame)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["checks"], indent=2), flush=True)
    if args.record_dir:
        print(capture_probe(args.source, args.asset_manifest, args.record_dir), flush=True)
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
