"""Evaluate an isolated right T2 linkage with a passive bidirectional fork."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import yaml


DT = .0001
PULSE_TICKS, FOLLOW_TICKS = 600, 200
TENDON_FORCE = .0008
GAP_MM = .008
MIN_STICK_RAD = .005
MIN_IMPULSE = 1.e-9
SIDES = (-1, 1)
ACTUATORS = ("extensor", "flexor")
NAMES = ("rm_trochanterfemur", "rm_tibia", "rm_tarsus1")


def xml_vector(values):
    return " ".join(map(str, values))


def source_model(source):
    rigging = source / "rigging.yaml"
    neutral = source / "pose/neutral/yaw_pitch_roll.yaml"
    legacy = source / "legacy/flygym1_seqikpy_yawpitchroll.xml"
    meshes = [source / "meshes/simplified_max2000faces" / f"l{name[1:]}.stl" for name in NAMES]
    rig = yaml.safe_load(rigging.read_bytes())
    angles = yaml.safe_load(neutral.read_bytes())["joint_angles"]
    knee_neutral = angles["lm_trochanterfemur-lm_tibia-pitch"]
    tarsus_neutral = angles["lm_tibia-lm_tarsus1-pitch"]
    source_joint = ET.parse(legacy).find(".//joint[@name='joint_RMTibia']")
    if source_joint.get("type") != "hinge" or source_joint.get("axis") != "0 1 0":
        raise ValueError("right middle leg must use the source +Y hinge")

    # Pitch is preserved by reflection across Y. Rotate the fixed bench femur
    # frame as a whole so that the source neutral tibia points down in the rig.
    theta = np.deg2rad(knee_neutral)
    cos, sin = np.cos(theta), np.sin(theta)
    inverse_mount = np.array([[cos, 0., sin], [0., 1., 0.], [-sin, 0., cos]])
    knee_anchor = np.asarray(rig[NAMES[1]]["pos"])
    mount_offset = -(inverse_mount.T @ knee_anchor)
    proximal_sites = []
    distal_sites = []
    tendons = []
    drives = []
    for sign, name in zip((1, -1), ACTUATORS, strict=True):
        anchor = knee_anchor + inverse_mount @ [sign * .06, 0., .18]
        proximal_sites.append(f'<site name="{name}_anchor" pos="{xml_vector(anchor)}"/>')
        distal_sites.append(f'<site name="{name}_insertion" pos="{sign * .06} 0 -.06"/>')
        tendons.append(f'<spatial name="{name}"><site site="{name}_anchor"/><site site="{name}_insertion"/></spatial>')
        drives.append(f'<general name="{name}" tendon="{name}" ctrlrange="0 1" gainprm="{-TENDON_FORCE}"/>')

    root = f"""
      <mujoco model="right_T2_passive_stick_bench">
        <compiler angle="degree"/>
        <option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"/>
        <default><geom contype="0" conaffinity="0"/><site size=".003"/></default>
        <asset>{''.join(f'<mesh name="{name}" file="{path.name}" scale="1000 -1000 1000"/>'
                         for name, path in zip(NAMES, meshes, strict=True))}</asset>
        <worldbody>
          <body name="{NAMES[0]}" pos="{xml_vector(mount_offset)}" euler="0 {-knee_neutral} 0">
            <geom type="mesh" mesh="{NAMES[0]}"/>
            {''.join(proximal_sites)}
            <body name="{NAMES[1]}" pos="{xml_vector(knee_anchor)}" euler="0 {knee_neutral} 0">
              <joint name="knee" type="hinge" axis="0 1 0" range="-30 30" stiffness=".0001" damping=".00002"/>
              <geom type="mesh" mesh="{NAMES[1]}" mass="{rig[NAMES[1]]['mass']}"/>
              {''.join(distal_sites)}
              <body name="{NAMES[2]}" pos="{xml_vector(rig[NAMES[2]]['pos'])}" euler="0 {tarsus_neutral} 0">
                <geom name="tarsus" type="mesh" mesh="{NAMES[2]}" mass="{rig[NAMES[2]]['mass']}"/>
              </body>
            </body>
          </body>
          <body name="stick" pos="0 .18 0">
            <inertial pos="0 0 -.4" mass="2e-6" diaginertia="2e-7 2e-7 1e-7"/>
            <joint name="stick" type="hinge" axis="0 1 0" range="-20 20" stiffness=".00002" damping=".00001"/>
            <geom name="negative_pad" type="box" size=".03 .12 .22" pos="-2 -.18 -.8"/>
            <geom name="positive_pad" type="box" size=".03 .12 .22" pos="2 -.18 -.8"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="tarsus" geom2="negative_pad" condim="1" solref=".001 1"/>
          <pair geom1="tarsus" geom2="positive_pad" condim="1" solref=".001 1"/>
        </contact>
        <tendon>{''.join(tendons)}</tendon>
        <actuator>{''.join(drives)}</actuator>
      </mujoco>"""
    model = mj.MjModel.from_xml_string(root, assets={path.name: path.read_bytes() for path in meshes})
    provenance = {str(path): sha256(path.read_bytes()).hexdigest() for path in (rigging, neutral, legacy, *meshes)}
    return model, provenance, (knee_neutral, tarsus_neutral)


def run(source):
    model, provenance, neutral = source_model(source)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    tarsus = model.geom("tarsus").id
    pads = [model.geom(name).id for name in ("negative_pad", "positive_pad")]
    by_pair = {frozenset((tarsus, pad)): i for i, pad in enumerate(pads)}
    mesh = model.geom_dataid[tarsus]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(np.float64)
    actual = vertices @ data.geom_xmat[tarsus].reshape(3, 3).T + data.geom_xpos[tarsus]
    low, high = actual.min(axis=0), actual.max(axis=0)
    inside_faces = [low[0] - GAP_MM, high[0] + GAP_MM]
    center_z = (low[2] + high[2]) / 2
    for i, sign in enumerate(SIDES):
        model.geom_pos[pads[i], 0] = inside_faces[i] + sign * model.geom_size[pads[i], 0]
        model.geom_pos[pads[i], 2] = center_z

    knee, stick = (model.joint(name).qposadr[0] for name in ("knee", "stick"))
    actuator = [model.actuator(name).id for name in ACTUATORS]
    flags = model.opt.disableflags
    severed = int(mj.mjtDisableBit.mjDSBL_CONTACT)
    wrench = np.empty(6)

    def drive(index, contact_enabled):
        model.opt.disableflags = flags if contact_enabled else flags | severed
        mj.mj_resetData(model, data)
        impulses, peaks = np.zeros(2), np.zeros(2)
        knee_pulse, stick_pulse = [], []
        tension = np.zeros(2)
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            data.ctrl[:] = 0.
            if index is not None and tick < PULSE_TICKS:
                data.ctrl[actuator[index]] = 1.
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            knee_pulse.append(float(data.qpos[knee]))
            stick_pulse.append(float(data.qpos[stick]))
            tension = np.maximum(tension, -data.actuator_force[actuator])
            force = np.zeros(2)
            for i, pair in enumerate(data.contact):
                side = by_pair.get(frozenset((pair.geom1, pair.geom2)))
                if side is not None:
                    mj.mj_contactForce(model, data, i, wrench)
                    force[side] += wrench[0]
            impulses += DT * force
            peaks = np.maximum(peaks, force)
        return {
            "knee_rad_range": [min(knee_pulse), max(knee_pulse)],
            "stick_rad_range": [min(stick_pulse), max(stick_pulse)],
            "face_peak_force_model_units": peaks.tolist(),
            "face_impulse_model_units_s": impulses.tolist(),
            "max_tendon_tension_model_units": tension.tolist(),
        }

    sham = drive(None, True)
    live = [drive(i, True) for i in range(2)]
    cut = [drive(i, False) for i in range(2)]
    model.opt.disableflags = flags
    checks = {
        "sham_zero_force_and_stick": not any(sham["face_impulse_model_units_s"]) and not any(sham["stick_rad_range"]),
        "selective_opposite_knee_motion": cut[0]["knee_rad_range"][0] < -MIN_STICK_RAD
        and cut[1]["knee_rad_range"][1] > MIN_STICK_RAD
        and all(x["max_tendon_tension_model_units"][i] > 0 and x["max_tendon_tension_model_units"][1 - i] == 0
                for i, x in enumerate(cut)),
        "bidirectional_stick": live[0]["stick_rad_range"][0] < -MIN_STICK_RAD
        and live[1]["stick_rad_range"][1] > MIN_STICK_RAD,
        "expected_face_impulses": all(x["face_impulse_model_units_s"][1 - i] > MIN_IMPULSE
                                      and x["face_impulse_model_units_s"][i] == 0 for i, x in enumerate(live)),
        "contact_cut_blocks_stick_for_both_pulses": all(not any(x["stick_rad_range"]) and
                                                       not any(x["face_impulse_model_units_s"]) for x in cut),
    }
    return {
        "scope": "Engineering benchtop candidate. Isolated fixed femur and first tarsus rigid relative to tibia. "
                 "Measured force is from the simulator. Activation and tendon anchors are hypothetical, with no neural trial.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "morphology_inputs_sha256": provenance,
        "source_neutral_knee_tarsus_deg": neutral,
        "axis": [0, 1, 0],
        "candidate_motor_IDs": {"extensor": {"MaleCNS": 830514, "MANC": 11489},
                                "flexor": {"MaleCNS": 804405, "MANC": 192299}},
        "gap_per_pad_mm": GAP_MM,
        "pad_inner_x_mm": inside_faces,
        "dt_s": DT,
        "pulse_ticks": PULSE_TICKS,
        "follow_ticks": FOLLOW_TICKS,
        "engineering_tendon_force_at_unit_control": TENDON_FORCE,
        "min_stick_displacement_rad": MIN_STICK_RAD,
        "min_face_impulse_model_units_s": MIN_IMPULSE,
        "force_order": ["negative_pad", "positive_pad"],
        "sham": sham,
        "contact_intact": dict(zip(ACTUATORS, live, strict=True)),
        "contact_cut": dict(zip(ACTUATORS, cut, strict=True)),
        "checks": checks,
        "isolated_mechanism_pass": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.source)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
