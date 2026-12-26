import json
from pathlib import Path
import mujoco as mj
import numpy as np
from simplified_flight.left_coxa_muscle_direction_check import DT_S, FOLLOW_TICKS, GRAVITY, JOINTS, MUSCLES, MotorActivation, PERTURBATION_RAD, PULSE_CONTROL, PULSE_TICKS, SETTLE_TICKS, perturbed_body
from simplified_flight.left_coxa_lateral_contact_check import SHAM_GAP_MM
body = Path("D:/Муха/data/reference/flymimic/flymimic/assets/models/best_combined_cvt3.xml")
assets = Path("remote_work/.tmp_vs_cockpit_pose_20261130/flymimic_manifest.json")
cockpit, _ = perturbed_body(body, assets, throttle_contact=True, right_pitch_controls=True,
                           left_knee_return_offset_rad=PERTURBATION_RAD, throttle_return_stiffness=.25)
model, data = cockpit.model, cockpit._data
mg = mj.mjtObj
actuators = [cockpit._id(mg.mjOBJ_ACTUATOR, a) for a in MUSCLES]
joints = [cockpit._id(mg.mjOBJ_JOINT, j) for j in JOINTS]
yaw_qpos = model.jnt_qposadr[joints[1]]
g = cockpit._id(mg.mjOBJ_GEOM, "LFCoxa_geom")
mesh = model.geom_dataid[g]
start = model.mesh_vertadr[mesh]
vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(np.float64)
gravity = -1000. * GRAVITY
neutral = MotorActivation()
for _ in range(SETTLE_TICKS):
    cockpit.step(neutral, effective_gravity_mm_s2=gravity)
initial = cockpit.snapshot()
view = cockpit.render_data()
rest = data.ctrl[actuators].copy()
jacobian = np.zeros((3, model.nv))
mj.mj_jacGeom(model, view, jacobian, None, g)
normal = jacobian[:, model.jnt_dofadr[joints[1]]]
normal = normal / np.linalg.norm(normal)

def trace(muscle=None, motor=neutral):
    cockpit.restore(initial)
    assert cockpit.snapshot() == initial
    rows = []
    for tick in range(PULSE_TICKS + FOLLOW_TICKS):
        data.ctrl[actuators] = rest
        if muscle is not None and tick < PULSE_TICKS:
            data.ctrl[actuators[muscle]] = PULSE_CONTROL
        s = cockpit.step(motor if tick < PULSE_TICKS else neutral, effective_gravity_mm_s2=gravity)
        center = view.geom_xpos[g] @ normal
        projected = vertices @ (view.geom_xmat[g].reshape(3,3).T @ normal) + center
        rows.append((view.qpos[yaw_qpos], center, projected.min(), projected.max(), s.controls.throttle, s.controls.pitch))
    return np.asarray(rows)

sham = trace()
window = np.array([sham[:, 2].min() - SHAM_GAP_MM, sham[:, 3].max() + SHAM_GAP_MM])
arms = {MUSCLES[0]: trace(muscle=0), MUSCLES[1]: trace(muscle=1), "throttle": trace(motor=MotorActivation(lf_tibia_extensor=1.)),
        "right_pitch_extensor": trace(motor=MotorActivation(rf_tibia_extensor=1.)),
        "right_pitch_flexor": trace(motor=MotorActivation(rf_tibia_flexor=1.))}
results = {}
for label, arm in arms.items():
    d = arm - sham
    results[label] = {"yaw_delta_range_rad": [d[:,0].min(),d[:,0].max()],
                      "center_normal_delta_mm": [d[:,1].min(),d[:,1].max()],
                      "face_margin_mm": [window[0] - arm[:,2].min(), arm[:,3].max() - window[1]],
                      "peak_throttle_pitch_diff": np.abs(d[:,4:6]).max(axis=0).tolist()}
print(json.dumps({"geom":"LFCoxa_geom","normal":normal.tolist(),"face_inner_projections_mm":window.tolist(),"samples":len(sham),
                  "results":results},allow_nan=False,indent=2))
