"""Probe passive proximal contact from two native left trochanter tendons."""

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
from .left_trochanter_contact_check import JOINTS, MIN_THROTTLE_RESPONSE, MUSCLES, THROTTLE_PULSE
from .plant import GRAVITY


FEMUR = "LFFemur_geom"
CALIBRATION_FORCE = 1.


def run(body, assets):
    with patch.object(fixture, "TOE", FEMUR), patch.object(fixture, "LOCKED_JOINTS", (JOINTS[0], JOINTS[2])):
        cockpit = fixture.make_fixture(body, assets)
    model, data = cockpit.model, cockpit._data

    def object_ids(kind, names):
        return [cockpit._id(kind, name) for name in names]

    actuators = object_ids(mj.mjtObj.mjOBJ_ACTUATOR, MUSCLES)
    if not np.all(model.actuator_trntype[actuators] == mj.mjtTrn.mjTRN_TENDON):
        raise ValueError("expected native tendon actuators")
    joints = object_ids(mj.mjtObj.mjOBJ_JOINT, (*JOINTS, "joint_LFTibia_pitch"))
    qpos = model.jnt_qposadr[joints[:3]]
    femur, *geoms = object_ids(mj.mjtObj.mjOBJ_GEOM, (FEMUR, *fixture.BLOCK_NAMES))
    locks = object_ids(mj.mjtObj.mjOBJ_EQUALITY, fixture.LOCK_NAMES)
    mocap = model.body_mocapid[object_ids(mj.mjtObj.mjOBJ_BODY, fixture.BLOCK_NAMES)]
    pairs = {frozenset((femur, geom)): i for i, geom in enumerate(geoms)}
    mesh = model.geom_dataid[femur]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(np.float64)

    gravity = -1000. * GRAVITY
    neutral = MotorActivation()
    throttle = MotorActivation(lf_tibia_extensor=THROTTLE_PULSE)
    for _ in range(SETTLE_TICKS):
        cockpit.step(neutral, effective_gravity_mm_s2=gravity)
    unlocked = cockpit.snapshot()
    lateral = [0, 2]
    reference = data.qpos[qpos].copy()
    model.eq_data[locks, 0] = reference[lateral] - model.qpos0[qpos[lateral]]
    data.eq_active[locks] = True
    view = cockpit.render_data()
    femur_origin = view.geom_xpos[femur].copy()
    jacobian = np.zeros((3, model.nv))
    mj.mj_jacGeom(model, view, jacobian, None, femur)
    trochanter_vec, knee_vec = jacobian[:, model.jnt_dofadr[[joints[1], joints[3]]]].T
    if knee_vec.any():
        raise ValueError("femur point must be upstream of the knee hinge")
    normal = trochanter_vec / np.linalg.norm(trochanter_vec)
    y = np.array([0., 1., 0.])
    quat = np.r_[1. + y @ normal, np.cross(y, normal)]
    data.mocap_quat[mocap] = quat / np.linalg.norm(quat)
    free = cockpit.snapshot()
    rest = data.ctrl[actuators].copy()
    wrench = np.empty(6)

    def bounds():
        rotation = view.geom_xmat[femur].reshape(3, 3)
        projection = vertices @ (rotation.T @ normal) + view.geom_xpos[femur] @ normal
        return float(projection.min()), float(projection.max())

    def contact_force(sample):
        forces = np.zeros(2)
        for i, contact in enumerate(sample.contact):
            side = pairs.get(frozenset((contact.geom1, contact.geom2)))
            if side is not None:
                mj.mj_contactForce(model, sample, i, wrench)
                forces[side] += wrench[0]
        return forces

    def trace(snapshot, muscle=None, gas=False):
        cockpit.restore(snapshot)
        if cockpit.snapshot() != snapshot:
            raise RuntimeError("common state did not restore exactly")
        samples = []
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            firing = tick < PULSE_TICKS
            data.ctrl[actuators] = rest
            if firing and muscle is not None:
                data.ctrl[actuators[muscle]] = PULSE_CONTROL
            state = cockpit.step(throttle if firing and gas else neutral, effective_gravity_mm_s2=gravity)
            samples.append((view.qpos[qpos].copy(), float(view.geom_xpos[femur] @ normal), bounds(),
                            (state.controls.throttle, state.controls.pitch), contact_force(data)))
        return tuple(np.asarray(column) for column in zip(*samples, strict=True))

    def place_face(index, surface):
        direction = 2 * index - 1
        center = surface + direction * fixture.HALF_Y_MM
        data.mocap_pos[mocap[index]] = femur_origin + (center - femur_origin @ normal) * normal

    # Use the proximal tangent and sham sweep to set the fixed opposing faces before
    # active trials. This removes direct knee geometry coupling, not reaction forces.
    free_sham = trace(free)
    cockpit.restore(free)
    initial = bounds()
    edges = [min(initial[0], free_sham[2][:, 0].min()) - fixture.SHAM_GAP_MM,
             max(initial[1], free_sham[2][:, 1].max()) + fixture.SHAM_GAP_MM]
    calibration = []
    for i, direction in enumerate((-1, 1)):
        cockpit.restore(free)
        place_face(i, initial[i] - direction * fixture.COLLISION_CONTROL_DEPTH_MM)
        sample = cockpit.render_data()
        mj.mj_applyFT(model, sample, direction * CALIBRATION_FORCE * normal, np.zeros(3),
                      sample.geom_xpos[femur], model.geom_bodyid[femur], sample.qfrc_applied)
        mj.mj_forward(model, sample)
        calibration.append(contact_force(sample))
    cockpit.restore(free)
    for i, edge in enumerate(edges):
        place_face(i, edge)
    engaged = cockpit.snapshot()
    engaged_sham = trace(engaged)
    free_gas = trace(free, gas=True)
    engaged_gas = trace(engaged, gas=True)
    results = {}
    all_traces = [free_sham, engaged_sham, free_gas, engaged_gas]
    for i, name in enumerate(MUSCLES):
        free_active, active = trace(free, muscle=i), trace(engaged, muscle=i)
        all_traces.extend((free_active, active))
        delta = free_active[1] - free_sham[1]
        results[name] = {
            "free_femur_normal_difference_mm_range": [float(delta.min()), float(delta.max())],
            "free_femur_normal_difference_mm_at_follow_end": float(delta[-1]),
            "face_peak_normal_force_model_units": active[4].max(axis=0).tolist(),
            "face_normal_impulse_model_units_s": (active[4].sum(axis=0) * DT_S).tolist(),
            "max_throttle_pitch_delta_vs_corresponding_sham": np.maximum(
                np.max(np.abs(free_active[3] - free_sham[3]), axis=0),
                np.max(np.abs(active[3] - engaged_sham[3]), axis=0),
            ).tolist(),
        }

    gas_response = float(np.max(np.abs(engaged_gas[3][:, 0] - engaged_sham[3][:, 0])))
    gas_drift = np.max(np.abs(engaged_gas[3] - free_gas[3]), axis=0)
    transverse_excursion = max(float(np.max(np.abs(a[0][:, lateral] - reference[lateral]))) for a in all_traces)
    ends = np.array([row["free_femur_normal_difference_mm_at_follow_end"] for row in results.values()])
    impulses = np.array([row["face_normal_impulse_model_units_s"] for row in results.values()])
    face = (ends > 0).astype(np.intp)
    checks = {
        "both_contact_force_positive_controls": bool(
            np.all(np.diag(calibration) > 0) and calibration[0][1] == calibration[1][0] == 0
        ),
        "sham_has_no_face_force": not bool(engaged_sham[4].any()),
        "transverse_constraints_hold": transverse_excursion <= fixture.MAX_TRANSVERSE_RAD,
        "opposite_native_femur_movement": bool(np.min(np.abs(ends)) >= fixture.MIN_FREE_DIFFERENCE_MM
                                              and face[0] != face[1]),
        "opposite_native_matching_face_impulses": bool(
            face[0] != face[1] and np.all(impulses[range(2), face] >= fixture.MIN_CONTACT_IMPULSE)
            and np.all(impulses[range(2), 1 - face] < fixture.MIN_CONTACT_IMPULSE)
        ),
        "native_antagonists_preserve_pitch_and_throttle": all(
            max(row["max_throttle_pitch_delta_vs_corresponding_sham"]) <= fixture.MAX_CONTROL_DRIFT
            for row in results.values()
        ),
        "throttle_only_stays_independent": (
            gas_response >= MIN_THROTTLE_RESPONSE and not bool(engaged_gas[4].any())
            and bool(np.all(gas_drift <= fixture.MAX_CONTROL_DRIFT))
        ),
    }
    cockpit.restore(unlocked)
    if cockpit.snapshot() != unlocked or data.eq_active[locks].any():
        raise RuntimeError("unlocked fixture did not restore")
    return {
        "scope": "Loaded seated left FlyMimic diagnostic. Two transverse trochanter axes held at the seated values. "
                 "Fixed frictionless faces sense the exact femur geom. Original pitch and throttle remain installed.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_diagnostic_sha256": sha256(Path(fixture.__file__).read_bytes()).hexdigest(),
        "body_xml_sha256": sha256(body.read_bytes()).hexdigest(),
        "asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "fixture_start_snapshot_sha256": sha256(engaged.integration_f64_le).hexdigest(),
        "dt_s": DT_S,
        "timing_ticks": {"settle": SETTLE_TICKS, "pulse": PULSE_TICKS, "follow": FOLLOW_TICKS},
        "antagonist_control": PULSE_CONTROL,
        "throttle_control": THROTTLE_PULSE,
        "effective_gravity_mm_s2": gravity,
        "geom": FEMUR,
        "face_normal_cabin_xyz": normal.tolist(),
        "jacobian_at_femur_center_mm_rad": {"trochanter": trochanter_vec.tolist(), "knee": knee_vec.tolist()},
        "face_inner_projections_mm": edges,
        "face_sham_clearance_mm": fixture.SHAM_GAP_MM,
        "positive_control": {
            "method": "Initial overlap plus external normal force at the femur center in a scratch forward solve only.",
            "overlap_mm": fixture.COLLISION_CONTROL_DEPTH_MM,
            "applied_force_model_units": CALIBRATION_FORCE,
            "face_normal_force_matrix": [row.tolist() for row in calibration],
        },
        "max_transverse_excursion_rad": transverse_excursion,
        "throttle_only": {
            "peak_throttle_delta_vs_sham": gas_response,
            "max_throttle_pitch_delta_faces_vs_free": gas_drift.tolist(),
            "peak_face_normal_force_model_units": engaged_gas[4].max(axis=0).tolist(),
            "free_peak_trochanter_pitch_delta_vs_sham_rad": float(np.max(np.abs(free_gas[0][:, 1] - free_sham[0][:, 1]))),
            "free_femur_normal_delta_vs_sham_mm_range": [
                float(np.min(free_gas[1] - free_sham[1])), float(np.max(free_gas[1] - free_sham[1])),
            ],
        },
        "thresholds": {"femur_motion_mm": fixture.MIN_FREE_DIFFERENCE_MM,
                       "contact_impulse_model_units_s": fixture.MIN_CONTACT_IMPULSE,
                       "transverse_excursion_rad": fixture.MAX_TRANSVERSE_RAD,
                       "control_delta": fixture.MAX_CONTROL_DRIFT, "throttle_response": MIN_THROTTLE_RESPONSE},
        "results": results,
        "checks": checks,
        "two_face_pass": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
