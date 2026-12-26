"""Probe two existing FlyMimic tendons from the same loaded seat."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import DT_S, MotorActivation
from .plant import GRAVITY
from .resident_proprio_throttle_check import PERTURBATION_RAD, perturbed_body


MUSCLES = ("LFC_pleural_remotor_and_abductor", "LFC_sternal_adductor")
JOINTS = ("joint_LFCoxa_roll", "joint_LFCoxa_yaw", "joint_LFCoxa_pitch")
SETTLE_TICKS, PULSE_TICKS, FOLLOW_TICKS = 500, 200, 300
PULSE_CONTROL = .10


def run(body, assets):
    cockpit, _ = perturbed_body(body, assets, throttle_contact=True, right_pitch_controls=True,
                                left_knee_return_offset_rad=PERTURBATION_RAD, throttle_return_stiffness=.25)
    model, data = cockpit.model, cockpit._data
    actuators = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in MUSCLES]
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
    toe = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "LFTarsus5_geom")
    if min(*actuators, *joints, toe) < 0:
        raise ValueError("a named author muscle, joint, or toe is absent")
    if not np.all(model.actuator_trntype[actuators] == mujoco.mjtTrn.mjTRN_TENDON):
        raise ValueError("expected two author tendon actuators")
    dofs, qpos = model.jnt_dofadr[joints], model.jnt_qposadr[joints]
    gravity = -1000. * GRAVITY
    neutral = MotorActivation()
    for _ in range(SETTLE_TICKS):
        cockpit.step(neutral, effective_gravity_mm_s2=gravity)
    initial = cockpit.snapshot()
    resting_control = data.ctrl[actuators].copy()
    view = cockpit.render_data()
    initial_coxa = view.qpos[qpos].copy()
    initial_toe = view.geom_xpos[toe].copy()

    def trace(active):
        cockpit.restore(initial)
        if cockpit.snapshot() != initial:
            raise RuntimeError("common seated start did not restore exactly")
        rows = []
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            data.ctrl[actuators] = resting_control
            if active is not None and tick < PULSE_TICKS:
                data.ctrl[actuators[active]] = PULSE_CONTROL
            state = cockpit.step(neutral, effective_gravity_mm_s2=gravity)
            moments = np.zeros((len(MUSCLES), len(JOINTS)))
            for i, actuator in enumerate(actuators):
                first = data.moment_rowadr[actuator]
                end = first + data.moment_rownnz[actuator]
                moment_by_dof = dict(zip(data.moment_colind[first:end], data.actuator_moment[first:end], strict=True))
                moments[i] = [moment_by_dof.get(dof, 0.) * data.actuator_force[actuator] for dof in dofs]
            # step() refreshes the scratch view at the new pose. The actuator
            # force and Jacobian above come from the dynamics step just taken.
            rows.append((moments, view.qpos[qpos].copy(), view.geom_xpos[toe].copy(), state.throttle_mm))
        return tuple(np.asarray(series) for series in zip(*rows, strict=True))

    sham = trace(None)
    results = {}
    for i, name in enumerate(MUSCLES):
        driven = trace(i)
        moment, angle, toe_xyz, throttle = [active - control for active, control in zip(driven, sham, strict=True)]
        pulse_moment = moment[:PULSE_TICKS, i]
        results[name] = {
            "mean_added_actuator_moment_during_pulse_model_units": pulse_moment.mean(axis=0).tolist(),
            "coxa_angle_difference_rad_at_pulse_end": angle[PULSE_TICKS - 1].tolist(),
            "coxa_angle_difference_rad_at_follow_end": angle[-1].tolist(),
            "toe_xyz_difference_mm_at_pulse_end": toe_xyz[PULSE_TICKS - 1].tolist(),
            "toe_xyz_difference_mm_at_follow_end": toe_xyz[-1].tolist(),
            "peak_abs_throttle_slide_difference_mm": float(np.abs(throttle).max()),
        }
    return {
        "scope": "Left FlyMimic tendon actuators, loaded seated model, one paired sham. No neural or vehicle ticks.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "body_xml_sha256": sha256(body.read_bytes()).hexdigest(),
        "body_asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "cockpit_model_identity": cockpit.model_identity,
        "common_snapshot_integration_sha256": sha256(initial.integration_f64_le).hexdigest(),
        "gravity_mm_s2": gravity, "dt_s": DT_S, "settle_ticks": SETTLE_TICKS,
        "pulse_ticks": PULSE_TICKS, "follow_ticks": FOLLOW_TICKS, "pulse_control": PULSE_CONTROL,
        "named_joint_order": JOINTS, "joint_axes_in_model_xml": model.jnt_axis[joints].tolist(),
        "initial_coxa_rad": initial_coxa.tolist(), "initial_toe_xyz_mm": initial_toe.tolist(),
        "sham_coxa_rad_at_follow_end": sham[1][-1].tolist(),
        "sham_toe_xyz_mm_at_follow_end": sham[2][-1].tolist(), "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("body", "assets", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
