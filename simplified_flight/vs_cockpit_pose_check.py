"""Check the fixed population VS readout on native pitch-camera exposures."""

import argparse
import ast
from base64 import b64decode
from dataclasses import replace
from gzip import decompress
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from . import vs_population_check as vs
from .cockpit import Cockpit, DT_S, MotorActivation
from .embodied import EmbodiedFlight
from .flight_vision import _EyeSampler
from .pitch_bench import PitchBench
from .plant import GRAVITY


TAU_MS = 50.0
SPEED_DEG_S = 30.0
RAMP_MS = 600
HOLD_MS = 600
RAMP_END_MS = vs.BASELINE_MS + RAMP_MS
TOTAL_MS = RAMP_END_MS + HOLD_MS
WINDOWS_MS = {
    "early_motion": (vs.BASELINE_MS + 50, vs.BASELINE_MS + 100),
    "motion": (vs.BASELINE_MS, RAMP_END_MS),
    "late_hold": (TOTAL_MS - 200, TOTAL_MS),
}
TARGET_XY = (5.0, 3.0)


class PitchRamp(PitchBench):
    """A prescribed +Y body rotation with neither translation nor actuator drive."""

    _center = (0.0, 0.0, 4.0)

    def __init__(self, sign):
        super().__init__(0.0)
        self.sign = sign

    def state(self):
        # Hold altitude/vertical-velocity gauge inputs as in the population assay.
        return replace(super().state(), foot_clearance=2.76)

    def step(self, throttle, pitch, yaw, roll):
        self.tick += 1
        now_ms = round(self.tick * self.dt * 1000)
        elapsed_ms = min(RAMP_MS, max(0, now_ms - vs.BASELINE_MS))
        self.pitch_rad = math.radians(self.sign * SPEED_DEG_S * elapsed_ms / 1000)
        return self.state()


class NeutralPilot:
    command = MotorActivation()

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        if induction or eyes.tick > tick:
            raise ValueError("nonneutral protocol")
        return (self.command,) * ticks


def accepted_population(bundle, parent):
    receipt = json.loads((parent / "vs_population_receipt.json").read_bytes())
    worker = bundle.read_bytes()
    if sha256(worker).hexdigest() != receipt["worker_sha256"]:
        raise ValueError("wrong archived worker")
    payload = ast.literal_eval(ast.parse(worker).body[0].value)
    files = json.loads(decompress(b64decode(payload, validate=True)))
    selected = {}
    for name in ("vs_visual_population_20261130.json", "vs_population_projection.json"):
        key = "remote_work/" + name
        contents = b64decode(files[key][1], validate=True)
        if sha256(contents).hexdigest() != receipt["inputs"][key]:
            raise ValueError(f"wrong parent input {name}")
        selected[name] = json.loads(contents)
    result = (parent / "vs_population_result.json").read_bytes()
    digest = sha256(result).hexdigest()
    if digest != receipt["outputs"]["vs_population_result.json"]:
        raise ValueError("wrong parent result")
    parent_result = json.loads(result)
    if (parent_result["fixed_ratio_for_traces"] != vs.FIXED_RATIO
            or TAU_MS not in parent_result["detector_lag_ms"]):
        raise ValueError("diagnostic no longer matches the parent parameters")
    rays, population = vs.prepare_population(
        selected["vs_visual_population_20261130.json"], selected["vs_population_projection.json"])
    return rays, population, digest


def run_arm(cockpit, checkpoint, sign, sampler):
    cockpit.restore(checkpoint)
    flight = EmbodiedFlight(PitchRamp(sign), cockpit, NeutralPilot(), TARGET_XY)
    pose0 = cockpit.observe()
    dt_ms = round(flight.plant.dt * 1000)
    exposure_ms = round(flight.eye_ticks * DT_S * 1000)
    if exposure_ms != 20 or TOTAL_MS % exposure_ms or TOTAL_MS % dt_ms:
        raise RuntimeError("unexpected visual exposure clock")
    measured_samples, fixed_samples, exposures = [], [], []

    def sample(plant, actor, eyes):
        measured_pose = actor.observe()
        frozen_pose = replace(pose0, tick=measured_pose.tick)
        fixed = flight._render_eye_frame(plant.state(), frozen_pose)
        time_ms = round(eyes.tick * DT_S * 1000)
        if time_ms != exposure_ms * len(exposures):
            raise AssertionError("optical exposures skipped or duplicated")
        measured_samples.append(1.0 - 2.0 * sampler.sample(eyes.right_rgb))
        fixed_samples.append(1.0 - 2.0 * sampler.sample(fixed.right_rgb))
        exposures.append({
            "time_ms": time_ms,
            "pitch_deg_about_plus_y": math.degrees(plant.pitch_rad),
            "neck_yaw_pitch_rad": measured_pose.neck_rad,
            "right_eye_origin_mm": measured_pose.right_eye.position_mm,
            "right_eye_rotation": measured_pose.right_eye.rotation,
            "right_rgb_sha256": sha256(eyes.right_rgb).hexdigest(),
            "left_rgb_sha256": sha256(eyes.left_rgb).hexdigest(),
            "neutral_pose_right_rgb_sha256": sha256(fixed.right_rgb).hexdigest(),
        })

    for _ in range(TOTAL_MS // dt_ms):
        flight.advance(capture=sample)
    if len(exposures) != TOTAL_MS // exposure_ms:
        raise AssertionError("missing visual exposures")
    inputs = {"measured_pose": measured_samples, "frozen_neutral_pose": fixed_samples}
    return exposures, {name: np.repeat(data, exposure_ms, axis=0) for name, data in inputs.items()}


def report_drive(inputs, held_inputs, population):
    def state(pixels):
        excitation, inhibition = vs.drives(pixels, population, TAU_MS)
        return np.column_stack((excitation, inhibition, vs.vs_voltage(excitation, inhibition, vs.FIXED_RATIO)))

    result = state(inputs) - state(held_inputs)
    delta_pixels = inputs - held_inputs
    return {
        "windows": {
            key: {"sampled_rms_contrast_vs_held": float(np.sqrt(np.mean(delta_pixels[a:b] ** 2))),
                  "mean_exc_inh_vs_mv_deltas": result[a:b].mean(axis=0).tolist()}
            for key, (a, b) in WINDOWS_MS.items()
        },
        "per_exposure_mean_exc_inh_vs_mv_deltas": result.reshape((-1, 20, 3)).mean(axis=1).tolist(),
    }


def check(source, manifest, bundle, parent, *, neck_reference_support=False):
    if mujoco.__version__ != "3.14.0":
        raise ValueError("this commissioning run pins MuJoCo 3.14.0")
    rays, population, parent_result_sha = accepted_population(bundle, parent)
    body = Cockpit(source, asset_manifest=manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_actuation=True, neck_reference_support=neck_reference_support)
    checkpoint = body.snapshot()
    sampler = _EyeSampler(rays, vs.SHAPE)
    arms = {name: run_arm(body, checkpoint, sign, sampler)
            for name, sign in (("held", 0), ("up", 1), ("down", -1))}
    held = arms["held"][1]
    for _, inputs in arms.values():
        for name in held:
            np.testing.assert_array_equal(inputs[name][:vs.BASELINE_MS], held[name][:vs.BASELINE_MS])
    metrics = {name: {kind: report_drive(array, held[kind], population)
                      for kind, array in inputs.items()} for name, (_, inputs) in arms.items()}
    report = {
        "schema": "mukha.vs-cockpit-pose-check.v1",
        "scope": "open-loop prescribed rotation; neutral motor drive; projected VS population readout",
        "graph_sha256": vs.GRAPH_ID,
        "receiver_body": 10112,
        "parent_result_sha256": parent_result_sha,
        "body_source_sha256": sha256(source.read_bytes()).hexdigest(),
        "body_asset_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "mujoco": mujoco.__version__,
        "exposure_ms": 20,
        "detector_lag_ms": TAU_MS,
        "engineering_ratio": vs.FIXED_RATIO,
        "sign_floor_mv": vs.V_FLOOR,
        "total_ms": TOTAL_MS,
        "speed_deg_s": SPEED_DEG_S,
        "window_ms": WINDOWS_MS,
        "eyes_published": "binocular",
        "eyes_used_by_vs": "right only",
        "pose_arms": "live passive MuJoCo pose versus fixed measured neutral MuJoCo pose",
        "metrics_vs_held": metrics,
        "exposures": {name: rows for name, (rows, _) in arms.items()},
    }
    if neck_reference_support:
        report["neck_reference_support"] = True
        report["cockpit_model_identity"] = checkpoint.model_identity
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "bundle", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--neck-reference-support", action="store_true")
    args = parser.parse_args()
    result = check(args.source, args.manifest, args.bundle, args.parent,
                   neck_reference_support=args.neck_reference_support)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
