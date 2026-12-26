"""Distinguish gravity, joint limits, and passive neck support on the real cockpit."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .cockpit import Cockpit, DT_S, MotorActivation
from .plant import GRAVITY


LUNAR_GRAVITY = -1000 * GRAVITY
LEGACY_IDENTITY = "5f245fae7a3f5cb1072382a44bc1969b14c3725a9c24794c740b8dce1f99c6e7"
NECK = ("neck_yaw", "neck_pitch")
DURATION_TICKS = round(0.12 / DT_S)


def observe_neck_force(body, gravity, *, static=False):
    body._set_gravity(gravity)
    data = body.render_data()
    dofs = [body.model.joint(name).dofadr[0] for name in NECK]
    if static:
        data.qvel.fill(0)
        mj.mj_forward(body.model, data)
    properties = ["qfrc_bias", "qfrc_passive", "qfrc_constraint", "qfrc_actuator", "qacc"]
    return {key: getattr(data, key)[dofs].tolist() for key in properties}


def follow(body, motors=MotorActivation(), gravity=LUNAR_GRAVITY):
    peak = np.zeros(2)
    last = body.observe()
    for _ in range(DURATION_TICKS):
        last = body.step(motors, effective_gravity_mm_s2=gravity)
        peak = np.maximum(peak, np.abs(last.neck_rad))
    return {"peak_abs_rad": peak.tolist(), "terminal_rad": last.neck_rad}


def check(source, manifest):
    if mj.__version__ != "3.14.0":
        raise ValueError("neck reference calibration pins MuJoCo 3.14.0")
    config = dict(asset_manifest=manifest, rest_gravity_mm_s2=LUNAR_GRAVITY, right_knee_actuation=True)
    free = Cockpit(source, **config)
    supported = Cockpit(source, neck_reference_support=True, **config)
    if free.model_identity != LEGACY_IDENTITY or supported.model_identity == free.model_identity:
        raise AssertionError("legacy identity or support configuration changed")
    force_free_zero_g = observe_neck_force(free, 0.0, static=True)
    force_free_lunar = observe_neck_force(free, LUNAR_GRAVITY, static=True)
    force_supported_lunar = observe_neck_force(supported, LUNAR_GRAVITY, static=True)
    if not (abs(force_free_zero_g["qfrc_bias"][1]) < 1e-12
            and -force_free_lunar["qfrc_bias"][1] > 0.2
            and force_free_lunar["qfrc_constraint"] == [0, 0]
            and force_supported_lunar["qfrc_actuator"] == [0, 0]):
        raise AssertionError("could not isolate gravity from the other forces")
    np.testing.assert_allclose(force_supported_lunar["qfrc_passive"], force_supported_lunar["qfrc_bias"],
                               rtol=0, atol=1e-12)
    free_run = follow(free)
    limit_force = observe_neck_force(free, LUNAR_GRAVITY)
    initial = supported.snapshot()
    neutral = follow(supported)
    if not (free_run["peak_abs_rad"][1] >= 0.599
            and limit_force["qfrc_constraint"][1] < -0.05
            and max(neutral["peak_abs_rad"]) < 0.005):
        raise AssertionError("model failed the neutral gravity contrast")
    commands = {}
    for axis, name in enumerate(NECK):
        for sign in (-1, 1):
            supported.restore(initial)
            motion = follow(supported, MotorActivation(**{name: float(sign)}))
            if sign * motion["terminal_rad"][axis] <= 0.005 or motion["peak_abs_rad"][axis] >= 0.6:
                raise AssertionError(f"limited or incorrect signed motion at {name} {sign}")
            release = follow(supported)
            if max(abs(angle) for angle in release["terminal_rad"]) >= 0.005:
                raise AssertionError("passive support failed to return to reference")
            commands[f"{name}:{sign:+}"] = {"drive": motion, "release": release}
    tilt = {}
    for degrees in (-18, 18):
        supported.restore(initial)
        angle = math.radians(degrees)
        gravity = (-LUNAR_GRAVITY * math.sin(angle), 0.0, LUNAR_GRAVITY * math.cos(angle))
        tilt[str(degrees)] = follow(supported, gravity=gravity)
        if max(tilt[str(degrees)]["peak_abs_rad"]) >= 0.10:
            raise AssertionError("neck travel exceeded the passive support envelope")
    return {
        "mujoco": mj.__version__,
        "legacy_model_identity": free.model_identity,
        "supported_model_identity": supported.model_identity,
        "legacy_neutral_zero_gravity": force_free_zero_g,
        "legacy_neutral_lunar_gravity": force_free_lunar,
        "supported_neutral_lunar_gravity": force_supported_lunar,
        "legacy_at_stop": limit_force,
        "legacy_neutral": free_run,
        "supported_neutral": neutral,
        "supported_signed_commands": commands,
        "supported_body_tilt_deg": tilt,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.source, args.manifest), indent=2, allow_nan=False))
