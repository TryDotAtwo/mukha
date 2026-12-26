"""Apply the bench T2 tendons to a second stock-load fork in the seated cockpit."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import cockpit as cabin
from .plant import GRAVITY
from .resident_proprio_throttle_check import PERTURBATION_RAD, perturbed_body
from .right_middle_leg_stick_check import (
    ACTUATORS, FOLLOW_TICKS, GAP_MM, MIN_IMPULSE, MIN_STICK_RAD, PULSE_TICKS,
    SIDES, TENDON_FORCE, xml_vector,
)


FOOT = "RMTarsus1_geom"
KNEE = "diagnostic_t2_knee"
FORK = "diagnostic_t2_fork"
PADS = ("diagnostic_t2_negative_pad", "diagnostic_t2_positive_pad")
KNEE_STIFFNESS = .0001
THROTTLE_RETURN = .25
SETTLE_TICKS = 500
TOE_LEVER_NOMINAL_MM = .86
TENDON_MOMENT_ARM_MM = .06
PIVOT_MM = np.array([-.547, -.118, 1.475])
PARKED_X = (-20., 20.)
CONTROL_ATOL = 1.e-6


def assemble(body, assets):
    install = cabin._install_cockpit

    def install_diagnostic(root, *args, **kwargs):
        existing_pairs = install(root, *args, **kwargs)
        world = root.find("worldbody")
        femur = world.find(".//body[@name='RMFemur']")
        tibia = femur.find("body[@name='RMTibia']")
        anchor = np.fromstring(tibia.get("pos"), sep=" ")
        cabin._passive_joint(tibia, KNEE, "0 1 0", "-.5 .5", str(KNEE_STIFFNESS), ".00002")
        tendon = root.find("tendon")
        actuator = root.find("actuator")
        # The authored weld hid an overlap of these two adjacent mesh shells.
        # As at the stock neck attachment, the new hinge supplies their interaction.
        contacts = root.find("contact")
        ET.SubElement(contacts, "exclude", body1="RMFemur", body2="RMTibia")
        for sign, role in zip((1, -1), ACTUATORS, strict=True):
            name = f"diagnostic_t2_{role}"
            origin, insertion = f"{name}_origin", f"{name}_insertion"
            ET.SubElement(femur, "site", name=origin, pos=xml_vector(anchor + [sign * .06, 0., .18]))
            ET.SubElement(tibia, "site", name=insertion, pos=f"{sign * .06} 0 -.06")
            span = ET.SubElement(tendon, "spatial", name=name)
            ET.SubElement(span, "site", site=origin)
            ET.SubElement(span, "site", site=insertion)
            # These are prescribed tensile forces through modeled paths, with no muscle activation state.
            ET.SubElement(actuator, "general", name=name, tendon=name, dyntype="none", gaintype="fixed",
                          biastype="none", gainprm="-1", ctrllimited="true", ctrlrange="0 .1")

        source = world.find("body[@name='cockpit_stick']")
        fork = deepcopy(source)
        fork.attrib.update(name=FORK, pos=xml_vector(PIVOT_MM))
        fork.find("joint").set("name", FORK)
        fork.remove(fork.find("geom[@name='stick_stem']"))
        for old, new, x in zip(("stick_fork_back", "stick_handle"), PADS, PARKED_X, strict=True):
            fork.find(f"geom[@name='{old}']").attrib.update(name=new, pos=f"{x} 0 .22")
            ET.SubElement(contacts, "pair", name=new, geom1=FOOT, geom2=new,
                          condim="1", solref=".001 1")
        world.append(fork)
        return existing_pairs

    with patch.object(cabin, "_install_cockpit", install_diagnostic):
        return perturbed_body(body, assets, throttle_contact=True, right_pitch_controls=True,
                              left_knee_return_offset_rad=PERTURBATION_RAD,
                              throttle_return_stiffness=THROTTLE_RETURN)[0]


def limits(history):
    return np.stack((history.min(axis=0), history.max(axis=0)), axis=-1).tolist()


def run(body, assets):
    cockpit = assemble(body, assets)
    model, data = cockpit.model, cockpit._data
    knee = model.joint(KNEE)
    knee_qpos, knee_dof = int(knee.qposadr[0]), int(knee.dofadr[0])
    stick_qpos = int(model.joint(FORK).qposadr[0])
    pads = [model.geom(name).id for name in PADS]
    foot = model.geom(FOOT).id
    drives = [model.actuator(f"diagnostic_t2_{role}").id for role in ACTUATORS]
    face_map = {frozenset((foot, pad)): index for index, pad in enumerate(pads)}
    pitch_map = {pair: index for index, pair in enumerate(cockpit._pair_ids)}
    gravity = -1000. * GRAVITY
    passive = cabin.MotorActivation()
    wrench = np.empty(6)

    # Balance the engineering knee at the unchanged author neutral pose under upright gravity.
    # No active holding, fixture, zero-gravity scene or special motor commands during this preparation.
    mj.mj_forward(model, data)
    gravity_moment = float(data.qfrc_bias[knee_dof])
    model.qpos_spring[knee_qpos] = data.qpos[knee_qpos] + gravity_moment / KNEE_STIFFNESS
    mj.mj_forward(model, data)
    initial_unexpected_knee_moment = float(data.qfrc_constraint[knee_dof])
    for _ in range(SETTLE_TICKS):
        cockpit.step(passive, gravity)
    start = cockpit.snapshot()

    # Estimate the stock required torque from CAD-scale levers. It only sets a predeclared force
    # bracket if the inherited bench setting cannot meet the displacement check with the stock load.
    fork_joint = model.joint(FORK)
    stock_stiffness = float(fork_joint.stiffness[0])
    fork_arm = .22
    static_force = stock_stiffness * MIN_STICK_RAD / fork_arm * TOE_LEVER_NOMINAL_MM / TENDON_MOMENT_ARM_MM
    bracket = (TENDON_FORCE, static_force, 2 * static_force, 4 * static_force)

    # Fix the pad positions from the full unloaded sham envelope before applying either antagonist.
    sham_bounds = [cabin._foot_bounds(model, cockpit.render_data(), FOOT)]
    for _ in range(PULSE_TICKS + FOLLOW_TICKS):
        cockpit.step(passive, gravity)
        sham_bounds.append(cabin._foot_bounds(model, cockpit._view, FOOT))
    low = np.min([bound[0] for bound in sham_bounds], axis=0)
    high = np.max([bound[1] for bound in sham_bounds], axis=0)
    center = (low + high) / 2
    inside_x = (low[0] - GAP_MM, high[0] + GAP_MM)
    for pad, sign, face in zip(pads, SIDES, inside_x, strict=True):
        model.geom_pos[pad] = np.array([face + sign * model.geom_size[pad, 0], *center[1:]]) - PIVOT_MM
    installed_pads = model.geom_pos[pads].copy()

    def trace(motors=passive, drive=None, force=0., *, connected=True):
        model.geom_pos[pads] = installed_pads
        if not connected:
            model.geom_pos[pads, 0] = PARKED_X
        cockpit.restore(start)
        history = []
        new_force, fore_force, tension = np.zeros(2), np.zeros(3), np.zeros(2)
        peak_face_force = np.zeros(2)
        peak_knee_moment = 0.
        for tick in range(PULSE_TICKS + FOLLOW_TICKS):
            if drive is not None:
                data.ctrl[drives[drive]] = force if tick < PULSE_TICKS else 0.
            state = cockpit.step(motors if tick < PULSE_TICKS else passive, gravity)
            tension = np.maximum(tension, -data.actuator_force[drives])
            peak_knee_moment = max(peak_knee_moment, abs(float(data.qfrc_actuator[knee_dof])))
            history.append((float(data.qpos[knee_qpos]), float(data.qpos[stick_qpos]),
                            state.controls.throttle, state.controls.pitch, *state.neck_rad,
                            *state.left_eye.position_mm, *state.right_eye.position_mm))
            face_for_tick = np.zeros(2)
            for contact_index, contact in enumerate(data.contact):
                pair = frozenset((contact.geom1, contact.geom2))
                side, fore = face_map.get(pair), pitch_map.get(pair)
                if side is not None or fore is not None:
                    mj.mj_contactForce(model, data, contact_index, wrench)
                    if side is not None:
                        face_for_tick[side] += wrench[0]
                    else:
                        fore_force[fore] += cabin.DT_S * wrench[0]
            new_force += cabin.DT_S * face_for_tick
            peak_face_force = np.maximum(peak_face_force, face_for_tick)
        samples = np.asarray(history)
        return {
            "ranges": dict(zip(("knee_rad", "fork_rad", "throttle", "pitch", "neck_yaw_rad", "neck_pitch_rad"),
                               limits(samples[:, :6]), strict=True)),
            "fork_face_peak_force": peak_face_force.tolist(),
            "fork_impulse": new_force.tolist(),
            "foreleg_impulse": fore_force.tolist(),
            "peak_tendon_force": tension.tolist(),
            "peak_knee_moment": peak_knee_moment,
        }, samples

    def successful(result, index):
        side = 1 - index    # extensor moves the right T2 toe and lower-pivot fork toward +X
        return (SIDES[side] * result["ranges"]["fork_rad"][side] >= MIN_STICK_RAD
                and result["fork_impulse"][side] > MIN_IMPULSE
                and result["fork_impulse"][index] == 0.)

    def inactive(result):
        return (not any(result["fork_impulse"]) and
                max(map(abs, result["ranges"]["fork_rad"])) < CONTROL_ATOL)

    sham, sham_trajectory = trace()
    load_cases = []
    for force in bracket:
        live = [trace(drive=index, force=force) for index in range(2)]
        outcomes = [x[0] for x in live]
        selected = all(successful(result, i) for i, result in enumerate(outcomes))
        load_cases.append({"force": force, "intended_bidirectional_response": selected,
                           "arms": dict(zip(ACTUATORS, outcomes, strict=True))})
        if selected:
            break

    cut = [trace(drive=index, force=force, connected=False) for index in range(2)]
    gas, _ = trace(cabin.MotorActivation(lf_tibia_extensor=1.))
    pitch_negative, _ = trace(cabin.MotorActivation(rf_tibia_extensor=1.))
    pitch_positive, _ = trace(cabin.MotorActivation(rf_tibia_flexor=1.))
    old_command = cabin.MotorActivation(lf_tibia_extensor=1., rf_tibia_extensor=1., neck_yaw=.1)
    challenge, challenge_trajectory = trace(old_command)
    concurrent = [trace(old_command, drive=index, force=force) for index in range(2)]
    cut_challenge, cut_challenge_trajectory = trace(old_command, connected=False)

    def old_channel_change(reference, candidate):
        delta = np.abs(reference[:, 2:] - candidate[:, 2:]).max(axis=0)
        return {
            "throttle": float(delta[0]), "pitch": float(delta[1]),
            "neck_rad": float(delta[2:4].max()), "eye_position_mm": float(delta[4:].max()),
        }

    cross_talk = {
        "t2_only": {role: old_channel_change(sham_trajectory, x[1])
                    for role, x in zip(ACTUATORS, live, strict=True)},
        "t2_and_old_controls": {role: old_channel_change(challenge_trajectory, x[1])
                                for role, x in zip(ACTUATORS, concurrent, strict=True)},
        "opening_fork_with_old_controls": old_channel_change(challenge_trajectory, cut_challenge_trajectory),
    }
    checks = {
        "sham_has_no_fork_response": inactive(sham),
        "balanced_neutral_knee_without_constraint_moment": (abs(initial_unexpected_knee_moment) < 1.e-12
            and max(map(abs, sham["ranges"]["knee_rad"])) < CONTROL_ATOL),
        "old_controls_exercised": (gas["ranges"]["throttle"][1] - sham["ranges"]["throttle"][1] > .001
            and pitch_positive["ranges"]["pitch"][1] > .001
            and pitch_negative["ranges"]["pitch"][0] < -.001
            and challenge["ranges"]["neck_yaw_rad"][1] > .001),
        "old_controls_alone_do_not_move_fork": all(inactive(x) for x in (gas, pitch_positive, pitch_negative, challenge)),
        "fork_contacts_require_opposite_antagonist_pulses": selected,
        "opposite_directions_survive_concurrent_gas_pitch_head": all(successful(x[0], i) for i, x in enumerate(concurrent)),
        "physical_separation_blocks_fork_only": (all(inactive(x[0]) for x in cut)
            and inactive(cut_challenge)
            and all(max(delta.values()) <= CONTROL_ATOL for delta in
                    (*cross_talk["t2_only"].values(), *cross_talk["t2_and_old_controls"].values(),
                     cross_talk["opening_fork_with_old_controls"]))),
        "opposite_unloaded_knee_motion_under_selective_tension": all(
            np.max(SIDES[i] * (arm[1][:, 0] - sham_trajectory[:, 0])) >= MIN_STICK_RAD
            and arm[0]["peak_tendon_force"][i] > 0 and arm[0]["peak_tendon_force"][1 - i] == 0
            for i, arm in enumerate(cut)),
    }
    return {
        "scope": ("Loaded engineering mechanism in pinned seated FlyMimic. RMTibia and RMTarsus1 geometry, mass and "
                  "hierarchy are authored. The new hinge, passive gravity preload, two tendon paths and force inputs "
                  "are engineering assumptions. Motor IDs annotate the candidate only. No neural activation or vehicle actuation."),
        "inputs_sha256": {str(path.absolute()): sha256(path.read_bytes()).hexdigest() for path in
                          (body, assets, Path(__file__), Path(cabin.__file__))},
        "mujoco_version": mj.__version__,
        "model_identity_before_diagnostic_sham_calibration": cockpit.model_identity,
        "start_tick": start.tick,
        "start_integration_sha256": sha256(start.integration_f64_le).hexdigest(),
        "candidate_motor_IDs": {"extensor": {"MaleCNS": 830514, "MANC": 11489},
                                "flexor": {"MaleCNS": 804405, "MANC": 192299}},
        "geometry": {"foot": FOOT, "fork_pivot_mm": PIVOT_MM.tolist(),
                     "pad_dims_mm_half": model.geom_size[pads].tolist(),
                     "pad_centers_mm_local": installed_pads.tolist(), "gap_mm": GAP_MM,
                     "sham_bounds_mm": [low.tolist(), high.tolist()], "inner_pad_x_mm": inside_x},
        "fork_load": {"inertia": model.body(FORK).inertia.tolist(), "mass": float(model.body(FORK).mass[0]),
                      "stiffness": stock_stiffness, "damping": float(model.dof_damping[fork_joint.dofadr[0]])},
        "knee": {"gravity_moment": gravity_moment, "passive_stiffness": KNEE_STIFFNESS,
                 "spring_reference_rad": float(model.qpos_spring[knee_qpos]),
                 "initial_constraint_moment": initial_unexpected_knee_moment,
                 "excluded_author_attachment_overlap": ["RMFemur", "RMTibia"]},
        "protocol": {"dt_s": cabin.DT_S, "pulse_ticks": PULSE_TICKS, "follow_ticks": FOLLOW_TICKS,
                     "gravity_mm_s2": gravity, "original_throttle_return_stiffness": THROTTLE_RETURN,
                     "min_fork_rad": MIN_STICK_RAD, "min_fork_contact_impulse": MIN_IMPULSE,
                     "old_control_absolute_tolerance": CONTROL_ATOL, "forces_model_units": bracket,
                     "static_bracket_toe_moment_arm_mm": TOE_LEVER_NOMINAL_MM,
                     "static_bracket_tendon_arm_mm": TENDON_MOMENT_ARM_MM,
                     "static_bracket_fork_arm_mm": fork_arm, "foreleg_order": [x[0] for x in cockpit._pairs],
                     "fork_face_order": ["negative_X", "positive_X"]},
        "sham": sham, "load_cases": load_cases, "final_test_force": force,
        "fork_cut": dict(zip(ACTUATORS, (x[0] for x in cut), strict=True)),
        "old_only": {"throttle": gas, "pitch_positive": pitch_positive, "pitch_negative": pitch_negative,
                     "concurrent_throttle_pitch_head": challenge, "concurrent_fork_cut": cut_challenge},
        "concurrent": dict(zip(ACTUATORS, (x[0] for x in concurrent), strict=True)),
        "cross_talk_trajectory_maxima": cross_talk,
        "checks": {name: bool(value) for name, value in checks.items()},
        "engineering_pass": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.body, args.assets)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
