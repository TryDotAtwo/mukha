"""Probe two author trochanter tendons against passive faces in the loaded cockpit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import left_coxa_lateral_contact_check as fixture
from .cockpit import DT_S, MotorActivation
from .left_coxa_muscle_direction_check import FOLLOW_TICKS, PULSE_CONTROL, PULSE_TICKS, SETTLE_TICKS
from .plant import GRAVITY


MUSCLES = ("LFF_trochanter_flexor_b", "LFF_trochanter_extensor")
JOINTS = ("joint_LFTrochanter_yaw", "joint_LFTrochanter_pitch", "joint_LFTrochanter_roll")
THROTTLE_PULSE = 1.
MIN_THROTTLE_RESPONSE = .001


def run(body, assets):
    # Reuse the diagnostic-only XML wrapper for the two transverse coordinates.
    with patch.object(fixture, "LOCKED_JOINTS", (JOINTS[0], JOINTS[2])):
        cockpit = fixture.make_fixture(body, assets)
    model, data = cockpit.model, cockpit._data
    actuators = [cockpit._id(mj.mjtObj.mjOBJ_ACTUATOR, name) for name in MUSCLES]
    if not np.all(model.actuator_trntype[actuators] == mj.mjtTrn.mjTRN_TENDON):
        raise ValueError("expected author tendon transmission")
    joints = [cockpit._id(mj.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
    qpos = model.jnt_qposadr[joints]
    knee = cockpit._id(mj.mjtObj.mjOBJ_JOINT, "joint_LFTibia_pitch")
    toe = cockpit._id(mj.mjtObj.mjOBJ_GEOM, fixture.TOE)
    locks = [cockpit._id(mj.mjtObj.mjOBJ_EQUALITY, name) for name in fixture.LOCK_NAMES]
    blocks = [cockpit._id(mj.mjtObj.mjOBJ_BODY, name) for name in fixture.BLOCK_NAMES]
    mocap = model.body_mocapid[blocks]
    geoms = [cockpit._id(mj.mjtObj.mjOBJ_GEOM, name) for name in fixture.BLOCK_NAMES]
    pairs = {frozenset((toe, geom)): i for i, geom in enumerate(geoms)}
    mesh = model.geom_dataid[toe]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(np.float64)
    gravity = -1000. * GRAVITY
    neutral = MotorActivation()
    throttle = MotorActivation(lf_tibia_extensor=THROTTLE_PULSE)
    for _ in range(SETTLE_TICKS):
        cockpit.step(neutral, effective_gravity_mm_s2=gravity)
    reference = data.qpos[qpos].copy()
    unlocked = cockpit.snapshot()
    model.eq_data[locks, 0] = reference[[0, 2]] - model.qpos0[qpos[[0, 2]]]
    data.eq_active[locks] = True
    view = cockpit.render_data()
    toe_origin = view.geom_xpos[toe].copy()
    jacobian = np.zeros((3, model.nv))
    mj.mj_jacGeom(model, view, jacobian, None, toe)
    thigh_vec, knee_vec = jacobian[:, model.jnt_dofadr[[joints[1], knee]]].T
    normal = thigh_vec - knee_vec * (thigh_vec @ knee_vec) / (knee_vec @ knee_vec)
    normal /= np.linalg.norm(normal)
    y = np.array([0., 1., 0.])
    quat = np.r_[1. + y @ normal, np.cross(y, normal)]
    data.mocap_quat[mocap] = quat / np.linalg.norm(quat)
    free = cockpit.snapshot()
    rest = data.ctrl[actuators].copy()
    wrench = np.empty(6, dtype=np.float64)

    def toe_bounds():
        rotation = view.geom_xmat[toe].reshape(3, 3)
        projection = vertices @ (rotation.T @ normal) + view.geom_xpos[toe] @ normal
        return float(projection.min()), float(projection.max())

    def contact_force(sample):
        force = np.zeros(2)
        for i, contact in enumerate(sample.contact):
            side = pairs.get(frozenset((contact.geom1, contact.geom2)))
            if side is not None:
                mj.mj_contactForce(model, sample, i, wrench)
                force[side] += wrench[0]
        return force

    def trace(snapshot, muscle=None, gas=False):
        cockpit.restore(snapshot)
        if cockpit.snapshot() != snapshot:
            raise RuntimeError("common seated start did not restore exactly")
        samples = []
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            data.ctrl[actuators] = rest
            firing = tick < PULSE_TICKS
            if muscle is not None and firing:
                data.ctrl[actuators[muscle]] = PULSE_CONTROL
            state = cockpit.step(throttle if gas and firing else neutral, effective_gravity_mm_s2=gravity)
            samples.append((view.qpos[qpos].copy(), float(view.geom_xpos[toe] @ normal), toe_bounds(),
                            (state.controls.throttle, state.controls.pitch), contact_force(data)))
        return tuple(np.asarray(column) for column in zip(*samples, strict=True))

    def place_face(index, surface):
        direction = (-1, 1)[index]
        center = surface + direction * fixture.HALF_Y_MM
        data.mocap_pos[mocap[index]] = toe_origin + (center - toe_origin @ normal) * normal

    # Build the face positions from sham before any active trace is read.
    free_sham = trace(free)
    cockpit.restore(free)
    bounds = toe_bounds()
    edges = [min(bounds[0], free_sham[2][:, 0].min()) - fixture.SHAM_GAP_MM,
             max(bounds[1], free_sham[2][:, 1].max()) + fixture.SHAM_GAP_MM]
    collector = []
    for i, direction in enumerate((-1, 1)):
        cockpit.restore(free)
        place_face(i, bounds[i] - direction * fixture.COLLISION_CONTROL_DEPTH_MM)
        collector.append(contact_force(cockpit.render_data()))
    cockpit.restore(free)
    for i, edge in enumerate(edges):
        place_face(i, edge)
    engaged = cockpit.snapshot()
    engaged_sham = trace(engaged)
    free_gas, engaged_gas = trace(free, gas=True), trace(engaged, gas=True)
    results = {}
    for i, name in enumerate(MUSCLES):
        free_active, active = trace(free, muscle=i), trace(engaged, muscle=i)
        dx = free_active[1] - free_sham[1]
        results[name] = {
            "free_toe_normal_difference_mm_range": [float(dx.min()), float(dx.max())],
            "free_toe_normal_difference_mm_at_follow_end": float(dx[-1]),
            "maximum_transverse_excursion_rad": max(float(np.max(np.abs(a[0][:, [0, 2]] - reference[[0, 2]])))
                                                    for a in (free_active, active)),
            "engaged_peak_normal_force_model_units": active[4].max(axis=0).tolist(),
            "engaged_normal_impulse_model_units_s": (active[4].sum(axis=0) * DT_S).tolist(),
            "maximum_normalized_throttle_pitch_difference": np.maximum(
                np.max(np.abs(free_active[3] - free_sham[3]), axis=0),
                np.max(np.abs(active[3] - engaged_sham[3]), axis=0),
            ).tolist(),
        }
    toe_final = np.array([arm["free_toe_normal_difference_mm_at_follow_end"] for arm in results.values()])
    impulses = np.array([arm["engaged_normal_impulse_model_units_s"] for arm in results.values()])
    desired_face = (toe_final > 0).astype(np.intp)
    gas_response = float(np.max(np.abs(engaged_gas[3][:, 0] - engaged_sham[3][:, 0])))
    gas_difference = np.max(np.abs(engaged_gas[3] - free_gas[3]), axis=0)
    checks = {
        "force_collector_detects_each_block_at_intentional_overlap": bool(
            np.all(np.diag(collector) > 0) and collector[0][1] == collector[1][0] == 0
        ),
        "engaged_sham_no_contact": not bool(engaged_sham[4].any()),
        "muscle_preserves_throttle_and_pitch": all(max(row["maximum_normalized_throttle_pitch_difference"])
                                                  <= fixture.MAX_CONTROL_DRIFT for row in results.values()),
        "transverse_constraints_hold": all(row["maximum_transverse_excursion_rad"] <= fixture.MAX_TRANSVERSE_RAD
                                            for row in results.values()),
        "throttle_only_recruits_original_throttle_without_face_contact": (
            gas_response >= MIN_THROTTLE_RESPONSE and not bool(engaged_gas[4].any()) and
            bool(np.all(gas_difference <= fixture.MAX_CONTROL_DRIFT))
        ),
        "opposite_free_toe_direction": bool(np.all(np.abs(toe_final) >= fixture.MIN_FREE_DIFFERENCE_MM)
                                           and desired_face[0] != desired_face[1]),
        "matching_opposite_face_contact": bool(desired_face[0] != desired_face[1] and np.all(
            impulses[range(2), desired_face] >= fixture.MIN_CONTACT_IMPULSE
        ) and np.all(impulses[range(2), 1 - desired_face] < fixture.MIN_CONTACT_IMPULSE)),
    }
    cockpit.restore(unlocked)
    if cockpit.snapshot() != unlocked or data.eq_active[locks].any():
        raise RuntimeError("unrestricted fixture state did not restore exactly")
    return {
        "scope": "Native left FlyMimic trochanter tendons under lunar seat load. Two other trochanter axes locked "
                 "at seated values. Opposed frictionless faces fixed while the actuators run. No policy or rocket ticks.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_module_sha256": sha256(Path(fixture.__file__).read_bytes()).hexdigest(),
        "body_xml_sha256": sha256(body.read_bytes()).hexdigest(),
        "body_asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "fixture_start_integration_sha256": sha256(engaged.integration_f64_le).hexdigest(),
        "timing_ticks": {"settle": SETTLE_TICKS, "pulse": PULSE_TICKS, "follow": FOLLOW_TICKS}, "dt_s": DT_S,
        "pulse_control": PULSE_CONTROL, "throttle_control": THROTTLE_PULSE, "joint_order": JOINTS,
        "coxa_trochanter_reference_rad": reference.tolist(), "face_normal_cabin_xyz": normal.tolist(),
        "local_normal_leverage_mm_rad": {"trochanter": float(normal @ thigh_vec), "knee": float(normal @ knee_vec)},
        "face_inner_projections_mm": edges, "face_gap_from_sham_mm": fixture.SHAM_GAP_MM,
        "face_order": fixture.BLOCK_NAMES, "collision_control_force": [a.tolist() for a in collector],
        "engaged_throttle_only_peak_throttle_difference": gas_response,
        "throttle_only_engaged_minus_free_max_control_difference": gas_difference.tolist(),
        "throttle_only_engaged_peak_face_force": engaged_gas[4].max(axis=0).tolist(),
        "thresholds": {"transverse_rad": fixture.MAX_TRANSVERSE_RAD, "control_difference": fixture.MAX_CONTROL_DRIFT,
                       "normal_motion_mm": fixture.MIN_FREE_DIFFERENCE_MM,
                       "normal_impulse": fixture.MIN_CONTACT_IMPULSE, "throttle_response": MIN_THROTTLE_RESPONSE},
        "results": results, "checks": checks, "two_face_pass": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("body", "assets", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
