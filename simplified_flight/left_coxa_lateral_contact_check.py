"""One-axis seat fixture for two author FlyMimic muscles and passive contact blocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import cockpit as cockpit_module
from .left_coxa_muscle_direction_check import (
    DT_S, FOLLOW_TICKS, GRAVITY, JOINTS, MUSCLES, MotorActivation, PERTURBATION_RAD,
    PULSE_CONTROL, PULSE_TICKS, SETTLE_TICKS, perturbed_body,
)


TOE = "LFTarsus5_geom"
LOCKED_JOINTS = (JOINTS[0], JOINTS[2])
LOCK_NAMES = ("test_coxa_z", "test_coxa_y")
BLOCK_NAMES = ("test_negative_y", "test_positive_y")
HALF_Y_MM = .05
SHAM_GAP_MM = .004
MAX_TRANSVERSE_RAD = .001
MAX_CONTROL_DRIFT = 1.e-6
MIN_FREE_DIFFERENCE_MM = .001
MIN_CONTACT_IMPULSE = 1.e-10
COLLISION_CONTROL_DEPTH_MM = .02


def make_fixture(body, assets):
    install = cockpit_module._install_cockpit

    def install_fixture(root, *args):
        pairs = install(root, *args)
        for name, joint in zip(LOCK_NAMES, LOCKED_JOINTS, strict=True):
            ET.SubElement(root.find("equality"), "joint", name=name, joint1=joint,
                          polycoef="0 0 0 0 0", active="false", solref="0.0002 1",
                          solimp="0.999 0.9999 0.00001")
        for side, name in zip((-1, 1), BLOCK_NAMES, strict=True):
            anchor = ET.SubElement(root.find("worldbody"), "body", name=name, mocap="true",
                                   pos=f"0 {side * 1000} 0")
            ET.SubElement(anchor, "geom", name=name, type="box", size=f"1 {HALF_Y_MM} 1",
                          contype="0", conaffinity="0")
            ET.SubElement(root.find("contact"), "pair", name=name, geom1=TOE, geom2=name,
                          condim="1", margin="0", gap="0")
        return pairs

    with patch.object(cockpit_module, "_install_cockpit", install_fixture):
        return perturbed_body(body, assets, throttle_contact=True, right_pitch_controls=True,
                              left_knee_return_offset_rad=PERTURBATION_RAD, throttle_return_stiffness=.25)[0]


def run(body, assets):
    cockpit = make_fixture(body, assets)
    model, data = cockpit.model, cockpit._data
    actuators = [cockpit._id(mj.mjtObj.mjOBJ_ACTUATOR, name) for name in MUSCLES]
    if not np.all(model.actuator_trntype[actuators] == mj.mjtTrn.mjTRN_TENDON):
        raise ValueError("fixture requires the author tendon actuators")
    joints = [cockpit._id(mj.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
    qpos = model.jnt_qposadr[joints]
    locks = [cockpit._id(mj.mjtObj.mjOBJ_EQUALITY, name) for name in LOCK_NAMES]
    mocap = model.body_mocapid[[cockpit._id(mj.mjtObj.mjOBJ_BODY, name) for name in BLOCK_NAMES]]
    foot = cockpit._id(mj.mjtObj.mjOBJ_GEOM, TOE)
    faces = [cockpit._id(mj.mjtObj.mjOBJ_GEOM, name) for name in BLOCK_NAMES]
    face_indices = {frozenset((foot, face)): i for i, face in enumerate(faces)}
    neutral = MotorActivation()
    gravity = -1000. * GRAVITY
    for _ in range(SETTLE_TICKS):
        cockpit.step(neutral, effective_gravity_mm_s2=gravity)
    reference = data.qpos[qpos].copy()
    unlocked = cockpit.snapshot()
    # A MuJoCo single-joint equality is relative to each joint's qpos0.
    model.eq_data[locks, 0] = reference[[0, 2]] - model.qpos0[qpos[[0, 2]]]
    data.eq_active[locks] = True
    free = cockpit.snapshot()
    view = cockpit.render_data()
    seated_toe = view.geom_xpos[foot].copy()
    resting_control = data.ctrl[actuators].copy()
    wrench = np.empty(6, dtype=np.float64)

    def contact_normals(sample):
        normal_force = np.zeros(len(faces))
        for index, contact in enumerate(sample.contact):
            face = face_indices.get(frozenset((contact.geom1, contact.geom2)))
            if face is not None:
                mj.mj_contactForce(model, sample, index, wrench)
                normal_force[face] += wrench[0]
        return normal_force

    def trace(start, active):
        cockpit.restore(start)
        if cockpit.snapshot() != start:
            raise RuntimeError("common fixture start did not restore exactly")
        q, toe, controls, normal, bounds = [], [], [], [], []
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            data.ctrl[actuators] = resting_control
            if active is not None and tick < PULSE_TICKS:
                data.ctrl[actuators[active]] = PULSE_CONTROL
            state = cockpit.step(neutral, effective_gravity_mm_s2=gravity)
            q.append(view.qpos[qpos].copy())
            toe.append(view.geom_xpos[foot].copy())
            controls.append((state.controls.throttle, state.controls.pitch))
            normal.append(contact_normals(data))
            low, high = cockpit_module._foot_bounds(model, view, TOE)
            bounds.append((low[1], high[1]))
        return tuple(np.asarray(series) for series in (q, toe, controls, normal, bounds))

    free_sham = trace(free, None)
    cockpit.restore(free)
    low, high = cockpit_module._foot_bounds(model, view, TOE)
    inner_y = [min(low[1], free_sham[4][:, 0].min()) - SHAM_GAP_MM,
               max(high[1], free_sham[4][:, 1].max()) + SHAM_GAP_MM]
    collision_control = []
    for face, direction, edge in zip(mocap, (-1, 1), (low[1], high[1]), strict=True):
        cockpit.restore(free)
        center_y = edge + direction * (HALF_Y_MM - COLLISION_CONTROL_DEPTH_MM)
        data.mocap_pos[face] = (seated_toe[0], center_y, seated_toe[2])
        collision_control.append(contact_normals(cockpit.render_data()))
    cockpit.restore(free)
    for face, direction, edge in zip(mocap, (-1, 1), inner_y, strict=True):
        data.mocap_pos[face] = (seated_toe[0], edge + direction * HALF_Y_MM, seated_toe[2])
    engaged = cockpit.snapshot()
    engaged_sham = trace(engaged, None)
    trace_pairs = [(free_sham, engaged_sham)]
    results = {}
    for i, name in enumerate(MUSCLES):
        free_active, active = trace(free, i), trace(engaged, i)
        trace_pairs.append((free_active, active))
        toe_delta = free_active[1] - free_sham[1]
        impulse = active[3].sum(axis=0) * DT_S
        results[name] = {"free_toe_xyz_difference_mm_at_follow_end": toe_delta[-1].tolist(),
                         "free_toe_y_difference_range_mm": [float(toe_delta[:, 1].min()), float(toe_delta[:, 1].max())],
                         "free_coxa_difference_rad_at_follow_end": (free_active[0][-1] - free_sham[0][-1]).tolist(),
                         "engaged_contact_max_normal_force": active[3].max(axis=0).tolist(),
                         "engaged_contact_normal_impulse": impulse.tolist(),
                         "engaged_contact_samples": (active[3] > 0).sum(axis=0).tolist()}
    transverse_excursion = max(float(np.max(np.abs(series[0][:, [0, 2]] - reference[[0, 2]])))
                               for pair in trace_pairs for series in pair)
    drift = np.max([np.max(np.abs(arm[s][2] - trace_pairs[0][s][2]), axis=0)
                    for arm in trace_pairs[1:] for s in (0, 1)], axis=0)
    ends_y = [value["free_toe_xyz_difference_mm_at_follow_end"][1] for value in results.values()]
    directions = ((-1, 1) if ends_y[0] < ends_y[1] else (1, -1))
    opposite_movement = all(sign * y >= MIN_FREE_DIFFERENCE_MM for sign, y in zip(directions, ends_y, strict=True))
    opposite_contact = all(value["engaged_contact_normal_impulse"][int(sign > 0)] >= MIN_CONTACT_IMPULSE and
                           value["engaged_contact_normal_impulse"][int(sign < 0)] < MIN_CONTACT_IMPULSE
                           for sign, value in zip(directions, results.values(), strict=True))
    checks = {
        "transverse_constraints_hold": transverse_excursion <= MAX_TRANSVERSE_RAD,
        "force_collector_detects_each_block_at_intentional_overlap": bool(
            np.all(np.diag(collision_control) > 0) and collision_control[0][1] == collision_control[1][0] == 0
        ),
        "engaged_sham_no_contact": not bool(engaged_sham[3].any()),
        "throttle_and_pitch_preserved": bool(np.all(drift <= MAX_CONTROL_DRIFT)),
        "opposite_free_toe_direction": opposite_movement,
        "matching_opposite_face_contact": opposite_movement and opposite_contact,
    }
    cockpit.restore(unlocked)
    if cockpit.snapshot() != unlocked or data.eq_active[locks].any():
        raise RuntimeError("variant did not restore the unrestrained fixture state")
    return {
        "scope": "Left seated body only. The fixture fixes left coxa Y/Z at their measured loaded references. "
                 "Two passive model blocks touch only the author toe geom. No policy, rocket, or simulation of the right muscle.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "body_xml_sha256": sha256(body.read_bytes()).hexdigest(),
        "body_asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "cockpit_model_identity_before_runtime_fixture_setup": cockpit.model_identity,
        "fixture_start_integration_sha256": sha256(engaged.integration_f64_le).hexdigest(),
        "gravity_mm_s2": gravity, "dt_s": DT_S, "settle_ticks": SETTLE_TICKS,
        "pulse_ticks": PULSE_TICKS, "follow_ticks": FOLLOW_TICKS, "pulse_control": PULSE_CONTROL,
        "coxa_coordinate_order": JOINTS, "coxa_reference_rad": reference.tolist(),
        "max_transverse_excursion_rad": transverse_excursion,
        "max_allowed_transverse_excursion_rad": MAX_TRANSVERSE_RAD,
        "max_throttle_pitch_difference": drift.tolist(), "max_allowed_control_difference": MAX_CONTROL_DRIFT,
        "face_order": BLOCK_NAMES, "face_inner_y_mm": inner_y, "face_gap_from_sham_extrema_mm": SHAM_GAP_MM,
        "collision_control_initial_overlap_mm": COLLISION_CONTROL_DEPTH_MM,
        "collision_control_normal_force_matrix": [row.tolist() for row in collision_control],
        "minimum_free_toe_difference_mm": MIN_FREE_DIFFERENCE_MM, "minimum_normal_impulse": MIN_CONTACT_IMPULSE,
        "engaged_sham_contact_max_normal_force": engaged_sham[3].max(axis=0).tolist(),
        "results": results, "checks": checks, "two_face_pass": all(checks.values()),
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
