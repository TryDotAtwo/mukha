"""Passive cockpit controls coupled by contact to the public FlyMimic body.

Coordinates are in millimetres in the cockpit frame (+X forward, +Y left,
+Z up). The author model's thorax support and left foreleg muscles are
retained. Neck torques and optional right foreleg probes are engineering
actuators. The pitch-only fork can use the historical torque profile or
the explicit mirrored-muscle hypothesis. The caller supplies activation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


DT_S = 0.0001
SOURCE_XML_SHA256 = "d67ff06d0c684599f00d5f33f8f8ac8ced01ab994c41341b551f8148b6d8aa0b"
_MUSCLE_REST = 0.0001
_THROTTLE_TRAVEL_MM = 0.3
_STICK_TRAVEL_RAD = 0.5
_THROTTLE_JOINT = "throttle_slide"
_STICK_JOINTS = ("stick_yaw", "stick_pitch", "stick_roll")
_NECK_JOINTS = ("neck_yaw", "neck_pitch")
# Neutral lunar-gravity bias from the pinned head mass, in model torque units.
# The spring stiffness budgets a 0.10 rad excursion for the load change at
# +/-18 degrees of body pitch plus the full signed neck actuator torque.
# The fixed damping is approximately critical at the reference pose.
_NECK_LUNAR_REFERENCE_BIAS = (0.00017112785820931533, -0.2149037185502216)
_NECK_SUPPORT_STIFFNESS = (0.12, 0.45)
_NECK_SUPPORT_DAMPING = (0.00609, 0.01372)
_RIGHT_PROBES = ("joint_RFCoxa_roll", "joint_RFCoxa_yaw", "joint_RFCoxa_pitch")
_RIGHT_KNEE = "joint_RFTibia_pitch"
_RIGHT_KNEE_MOTORS = ("cockpit_right_tibia_extensor", "cockpit_right_tibia_flexor")
RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS = 0.16
_LEFT_KNEE_LANDMARKS = ("LFFemur", "LFTibia", "LFTarsus1")
_RIGHT_KNEE_LANDMARKS = ("RFFemur", "RFTibia", "RFTarsus1")
_PAIRS = (
    ("foreleg_throttle_contact", "LFTarsus5_geom", "throttle_pad"),
    ("foreleg_stick_contact", "RFTarsus5_geom", "stick_handle"),
)
_FORK_PAIR = ("foreleg_stick_back_contact", "RFTarsus5_geom", "stick_fork_back")
# Non-tibial channels with a single named counterpart per side. These are
# muscle control inputs, never stick coordinates or joint torques.
PROXIMAL_TENDONS = (
    "C_sternal_anterior_rotator", "C_sternal_posterior_rotator",
    "C_sternal_adductor", "C_pleural_remotor_and_abductor",
    "F_trochanter_extensor", "F_accesory_trochanter_flexor",
)
PROXIMAL_NAMES = tuple(side + 'F' + name for side in ('L','R') for name in PROXIMAL_TENDONS)
Vec3 = tuple[float, float, float]
KNEE_OPENING='knee-atan2-separate-xyz-v1'


def knee_opening(proximal,distal):
    """Angle at the tibia. Keep products and additions separately rounded.

    Only three components are involved. A BLAS dot may silently contract
    products on one CPU and round them before accumulation on another.
    """
    x,y,z=map(float,proximal)
    a,b,c=map(float,distal)
    u,v,w=y*c-z*b,z*a-x*c,x*b-y*a
    return math.atan2(math.sqrt((u*u+v*v)+w*w),(x*a+y*b)+z*c)


@dataclass(frozen=True)
class MotorActivation:
    """External muscle activation [0, 1] and signed neck drives [-1, 1]."""

    lf_tibia_extensor: float = 0.0
    neck_yaw: float = 0.0
    neck_pitch: float = 0.0
    lf_tibia_flexor: float = 0.0
    rf_tibia_extensor: float = 0.0
    rf_tibia_flexor: float = 0.0
    proximal: tuple[float, ...] = ()  # PROXIMAL_NAMES, empty resets every muscle to rest


@dataclass(frozen=True)
class CockpitControls:
    throttle: float
    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True)
class Pose:
    position_mm: Vec3
    rotation: tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class ControlGeom:
    name: str
    pose: Pose
    half_size_mm: Vec3
    kind: str


@dataclass(frozen=True)
class PairContact:
    name: str
    geom_names: tuple[str, str]
    count: int


PitchContactForces = tuple[tuple[float, ...], tuple[float, ...]]


@dataclass(frozen=True)
class CockpitState:
    tick: int
    time_s: float
    throttle_mm: float
    stick_rad: tuple[float, float, float]
    controls: CockpitControls
    left_knee_rad: float
    neck_rad: tuple[float, float]
    thorax: Pose
    head: Pose
    left_eye: Pose
    right_eye: Pose
    control_geoms: tuple[ControlGeom, ...]
    contacts: tuple[PairContact, ...]
    step_contacts: tuple[PairContact, ...]
    right_knee_rad: float
    right_knee_opening_rad: float | None = None
    # Current front and rear pitch faces, one compressive normal force per contact.
    pitch_contact_normal_force_model_units: PitchContactForces | None = None
    left_knee_opening_rad: float | None = None


@dataclass(frozen=True)
class CockpitSnapshot:
    model_identity: str
    tick: int
    effective_gravity_mm_s2: Vec3
    integration_f64_le: bytes
    last_contact_counts: tuple[int, ...]


def _object_id(model, kind, name: str) -> int:
    index = mj.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"FlyMimic cockpit object missing: {name}")
    return index


def _source_assets(source: Path, root: ET.Element, manifest: Path | None) -> dict[str, bytes]:
    expected = None
    if manifest is not None:
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        expected = {entry["path"].split("/models/", 1)[-1]: entry["sha256"] for entry in files}
    assets = {}
    for mesh in root.findall("./asset/mesh[@file]"):
        relpath = PurePosixPath(mesh.attrib["file"])
        if relpath.parts[:2] != ("meshes", "stl") or ".." in relpath.parts:
            raise ValueError(f"unexpected FlyMimic mesh path: {relpath}")
        contents = source.parent.joinpath(*relpath.parts).read_bytes()
        key = relpath.as_posix()
        if expected is not None and hashlib.sha256(contents).hexdigest() != expected.get(key):
            raise ValueError(f"FlyMimic mesh does not match the supplied manifest: {key}")
        assets[key] = contents
    return assets


def _numbers(values) -> str:
    return " ".join(format(value, ".17g") for value in values)


def _foot_bounds(model, data, name: str) -> tuple[np.ndarray, np.ndarray]:
    geom = _object_id(model, mj.mjtObj.mjOBJ_GEOM, name)
    mesh = model.geom_dataid[geom]
    first = model.mesh_vertadr[mesh]
    count = model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[first:first + count].astype(np.float64)
    world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    return world.min(axis=0), world.max(axis=0)


def _passive_joint(body, name, axis, travel, stiffness, damping, *, kind="hinge"):
    joint = ET.SubElement(body, "joint", name=name, type=kind, axis=axis, limited="true",
                  range=travel, stiffness=stiffness, damping=damping, armature="0")
    if kind == "hinge":
        joint.attrib.update(solreflimit="0.001 1", solimplimit="0.98 0.999 0.005")
    return joint


def _motor(actuator, joint, *, torque):
    ET.SubElement(actuator, "motor", name=f"cockpit_{joint}_motor", joint=joint,
                  ctrllimited="true", ctrlrange="-1 1", gear=torque,
                  forcelimited="true", forcerange="-1 1")


def _right_knee_actuators(world, equality, actuators, *, passive_centering=False,
                          spring_reference_rad=0.0):
    equality.remove(equality.find(f"joint[@joint1='{_RIGHT_KNEE}']"))
    knee = world.find(f".//joint[@name='{_RIGHT_KNEE}']")
    # On the author right leg near q=0, increasing +Y knee rotation increases
    # the femur–tibia opening angle. The short positive travel keeps the knee
    # on that side of maximum extension. These torque scales are estimates.
    stiffness = str(RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS) if passive_centering else "0.025"
    knee.attrib.update(limited="true", range="-0.25 0.05", stiffness=stiffness, damping="0.006",
                       solreflimit="0.001 1", solimplimit="0.98 0.999 0.005")
    if spring_reference_rad != 0.0:
        knee.set("springref", str(spring_reference_rad))
    for name, torque in zip(_RIGHT_KNEE_MOTORS, ("0.012", "-0.012")):
        ET.SubElement(actuators, "motor", name=name, joint=_RIGHT_KNEE,
                      ctrllimited="true", ctrlrange="0 1", gear=torque,
                      forcelimited="true", forcerange="0 1")


def _install_stick(world, bounds, gap, pitch_only, fork_offset_mm):
    low, high = bounds
    mid = (low + high) / 2
    if pitch_only:
        if fork_offset_mm:
            shift = np.array((fork_offset_mm, 0., 0.))
            low, high, mid = low + shift, high + shift, mid + shift
        # Two spaced faces on one passive lever. The toe can push the front
        # and back independently with clearance at the neutral knee angle.
        pivot = mid - (0.0, 0.0, 0.22)
        size = (0.01, 0.075, 0.085)
        front = (high[0] + gap + size[0] - pivot[0], 0.0, 0.22)
        back = (low[0] - gap - size[0] - pivot[0], 0.0, 0.22)
        pads = (("stick_handle", front, size, 0.0), ("stick_fork_back", back, size, 0.0))
        stem = (0.0, 0.0, 0.15)
        joints = ((_STICK_JOINTS[1], "0 1 0"),)
    else:
        handle = np.array([0.035, 0.025, 0.22])
        size = (0.065, 0.065, 0.06)
        # The oblique face permits torque about every gimbal axis.
        yaw = -0.55
        normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        edge = np.array([high[0], low[1], mid[2]])
        center = mid + normal * ((edge - mid) @ normal + gap + size[0])
        pivot = center - handle
        pads = (("stick_handle", handle, size, yaw),)
        stem = handle
        joints = tuple(zip(_STICK_JOINTS, ("0 0 1", "0 1 0", "1 0 0")))

    stick = ET.SubElement(world, "body", name="cockpit_stick", pos=_numbers(pivot))
    # A mechanical ballast places the total COM at the gimbal, so a
    # translating cabin exerts no direct torque on the unloaded stick.
    ET.SubElement(stick, "inertial", pos="0 0 0", mass="0.004",
                  diaginertia="0.00008 0.00008 0.00006")
    for joint, axis in joints:
        _passive_joint(stick, joint, axis, "-0.5 0.5", "0.01", "0.001")
    ET.SubElement(stick, "geom", name="stick_stem", type="capsule", size="0.025",
                  fromto=_numbers((0, 0, 0, *stem)), mass="0.0008",
                  contype="0", conaffinity="0", rgba="0.35 0.42 0.48 1")
    for name, center, half_sizes, yaw in pads:
        ET.SubElement(stick, "geom", name=name, type="box", pos=_numbers(center),
                      euler=_numbers((0, 0, yaw)), size=_numbers(half_sizes), mass="0.001",
                      contype="0", conaffinity="0", rgba="0.22 0.35 0.44 1")


def _throttle_frame(model, data, layout, gap):
    """Set the pad from the relaxed anatomy only, before any neural trial."""
    if layout == 'longitudinal':
        return None
    foot = _object_id(model, mj.mjtObj.mjOBJ_GEOM, _PAIRS[0][1])
    muscle = _object_id(model, mj.mjtObj.mjOBJ_ACTUATOR, 'LFTibia_extensor_93932')
    knee = _object_id(model, mj.mjtObj.mjOBJ_JOINT, 'joint_LFTibia_pitch')
    adr = int(model.actuator_actadr[muscle])
    if adr < 0:
        raise ValueError('extensor has no muscle state')
    probe = mj.MjData(model)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, buf, spec)
    mj.mj_setState(model, probe, buf, spec)
    probe.act[adr] = model.actuator_ctrlrange[muscle, 1]
    mj.mj_forward(model, probe)
    def unit(v):
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError('degenerate extensor direction')
        return v / norm
    mesh = model.geom_dataid[foot]
    lo = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[lo:lo + model.mesh_vertnum[mesh]].astype(np.float64)
    vertices = vertices @ data.geom_xmat[foot].reshape(3, 3).T + data.geom_xpos[foot]
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    if layout == 'tangent':
        torque = (probe.qfrc_actuator - data.qfrc_actuator)[model.jnt_dofadr[knee]]
        axis = unit(np.sign(torque) * np.cross(data.xaxis[knee], center - data.xanchor[knee]))
    elif layout in ('acceleration', 'level', 'grip'):
        jac = np.empty((3, model.nv))
        mj.mj_jac(model, data, jac, None, center, model.geom_bodyid[foot])
        axis = unit(jac @ (probe.qacc - data.qacc))
        if layout in ('level', 'grip') and np.any(model.opt.gravity):
            normal = unit(model.opt.gravity)
            # The closest unit direction to the free response among axes
            # with zero gravitational loading at the reference posture.
            axis = unit(axis - (axis @ normal) * normal)
    else:
        raise ValueError('unknown slider axis')
    basis = np.eye(3)[np.argmin(abs(axis))]
    z = unit(np.cross(axis, basis))
    y = np.cross(z, axis)
    orientation = np.column_stack((axis, y, z))
    local = vertices @ orientation
    position = (local.max(axis=0) + local.min(axis=0)) / 2
    position[0] = local[:, 0].max() + gap + 0.01
    sites = None
    if layout == 'grip':
        # Assemble the hinge on the actual support point. The pad has no
        # initial preload, even when the source keyframe differs from qpos0.
        tips = local[:, 0] == local[:, 0].max()
        world = vertices[tips].mean(axis=0)
        position[0] = local[:, 0].max() + 0.01
        toe = model.geom_bodyid[foot]
        anchor = data.xmat[toe].reshape(3, 3).T @ (world - data.xpos[toe])
        sites = (model.body(toe).name, anchor, orientation.T @ world - position)
    return orientation @ position, axis, y, sites


def _install_cockpit(root, left_bounds, right_bounds, enabled, throttle_gap, stick_gap, probes,
                     right_knee, neck_reference_support, right_knee_passive_centering,
                     right_knee_spring_reference_rad, fork_offset_mm, throttle_return_stiffness, throttle_damping, throttle_frame,
                     mirrored=False):
    world = root.find("worldbody")
    head = world.find(".//body[@name='Head']")
    actuators = root.find("actuator")
    for index, (joint, axis) in enumerate(zip(_NECK_JOINTS, ("0 0 1", "0 1 0"))):
        neck = _passive_joint(head, joint, axis, "-0.6 0.6", "0.005", "0.0005")
        if neck_reference_support:
            spring = _NECK_SUPPORT_STIFFNESS[index]
            neck.attrib.update(
                stiffness=str(spring), damping=str(_NECK_SUPPORT_DAMPING[index]),
                springref=str(_NECK_LUNAR_REFERENCE_BIAS[index] / spring),
            )
        _motor(actuators, joint, torque="0.01")
    if probes:
        # Geometry and a conservative envelope around the author right-leg
        # rest pose. These generic torques have no mapped MaleCNS unit.
        equality = root.find("equality")
        for joint in _RIGHT_PROBES:
            equality.remove(equality.find(f"joint[@joint1='{joint}']"))
            source_joint = world.find(f".//joint[@name='{joint}']")
            source_joint.attrib.update(limited="true", range="-0.30 0.30",
                                       damping="0.02", stiffness="0.03")
            _motor(actuators, joint, torque="0.06")
    if right_knee and not mirrored:
        _right_knee_actuators(world, root.find("equality"), actuators,
                              passive_centering=right_knee_passive_centering,
                              spring_reference_rad=right_knee_spring_reference_rad)

    left_low, left_high = left_bounds
    left_mid = (left_low + left_high) / 2
    throttle_pos = (left_high[0] + throttle_gap + 0.01, left_mid[1], left_mid[2])
    alignment = {}
    if throttle_frame is not None:
        throttle_pos, axis, second, sites = throttle_frame
        alignment['xyaxes'] = _numbers((*axis, *second))
    throttle = ET.SubElement(world, "body", name="throttle_slider", pos=_numbers(throttle_pos), **alignment)
    # For the unloaded translational joint the armature is zero.
    slider_mass = 0.001
    damping = 0.002 if throttle_damping == "stock" else 2 * np.sqrt(slider_mass * throttle_return_stiffness)
    _passive_joint(throttle, _THROTTLE_JOINT, "1 0 0", "-0.05 0.3",
                   str(throttle_return_stiffness), str(damping), kind="slide")
    ET.SubElement(throttle, "geom", name="throttle_pad", type="box", size="0.01 0.15 0.15",
                  mass=str(slider_mass), contype="0", conaffinity="0", rgba="0.2 0.6 0.8 1")

    if throttle_frame is not None and sites is not None and enabled[0]:
        name, foot_site, slider_site = sites
        for parent, pos, label in ((world.find(f".//body[@name='{name}']"), foot_site, 'toe_grip'),
                                   (throttle, slider_site, 'lever_grip')):
            ET.SubElement(parent, 'site', name=label, pos=_numbers(pos), size='0.01', rgba='0 0 0 0')
        # Adopt the existing joint limit's time constant and impedance.
        ET.SubElement(root.find('equality'), 'connect', name='throttle_grip',
                      site1='toe_grip', site2='lever_grip', solref='0.001 1', solimp='0.98 0.999 0.005')
        enabled = (False, enabled[1])  # the grasp solely owns this interface
    _install_stick(world, right_bounds, stick_gap, right_knee, fork_offset_mm)

    contacts = root.find("contact")
    if contacts is None:
        contacts = ET.SubElement(root, "contact")
    # The source head and thorax shells overlap at the fixed neck. Enabling
    # the neck's hinges must not turn that joint attachment into a collider.
    ET.SubElement(contacts, "exclude", body1="Thorax", body2="Head")
    if probes:
        ET.SubElement(contacts, "exclude", body1="Thorax", body2="RFCoxa")
    pairs = (*_PAIRS, _FORK_PAIR) if right_knee else _PAIRS
    if right_knee:
        enabled = (*enabled, enabled[1])
    for on, (name, foot, control) in zip(enabled, pairs):
        if on:
            ET.SubElement(contacts, "pair", name=name, geom1=foot, geom2=control,
                          condim="3", friction="0.5 0.5 0.005 0.0001 0.0001")

    # Adding joints changes keyframe addresses. Restore the relaxed author
    # joint positions by name after compilation, before beginning the clock.
    root.remove(root.find("keyframe"))
    root.find("size").attrib.pop("nkey", None)
    return pairs


class Cockpit:
    """Physical body and controls. Optional neck preload is tuned for upright lunar gravity."""

    def __init__(
        self, source_xml: str | Path, *, asset_manifest: str | Path | None = None,
        dt_s: float = DT_S, relax_time_s: float = 2.0, rest_gravity_mm_s2: float = 0.0,
        throttle_gap_mm: float = 0.01, stick_gap_mm: float = 0.01,
        throttle_contact: bool = True, stick_contact: bool = True,
        right_foreleg_diagnostics: bool = False, right_knee_actuation: bool = False,
        neck_reference_support: bool = False, right_knee_sensing: bool = False,
        right_knee_passive_centering: bool = False, pitch_contact_force_sensing: bool = False,
        right_knee_spring_reference_rad: float = 0.0,
        pitch_fork_offset_mm: float = 0.0,
        left_knee_return_offset_rad: float = 0.0,
        throttle_return_stiffness: float = 0.5,
        throttle_damping: str = "stock",
        throttle_axis: str = "longitudinal",
        throttle_balance: str = "single",
        right_knee_model: str = "torque",
        muscle_step: str = "native",
        t1_passive: str = "source",
    ):
        if dt_s != DT_S:
            raise ValueError(f"cockpit clock must be {DT_S} seconds per tick")
        if right_knee_model not in ("torque", "mirrored_muscles"):
            raise ValueError("unknown right foreleg model")
        if muscle_step not in ("native","held"):
            raise ValueError("unknown muscle integration mode")
        self.muscle_step = muscle_step
        self.mirrored = right_knee_model == "mirrored_muscles"
        if t1_passive not in ("source","published-median","published-continuous") or (t1_passive!="source" and not self.mirrored):
            raise ValueError("the T1 reference requires mirrored muscles")
        continuous = t1_passive == "published-continuous"
        if continuous and muscle_step != "held":
            raise ValueError("continuous T1 preparation requires held integration")
        if self.mirrored and (not right_knee_actuation or right_knee_passive_centering
                              or right_knee_spring_reference_rad or left_knee_return_offset_rad):
            raise ValueError("mirrored muscles require the pitch fork without extra knee springs")
        if right_foreleg_diagnostics and right_knee_actuation:
            raise ValueError("choose the right-knee actuator or the independent right-coxa diagnostics")
        if type(neck_reference_support) is not bool:
            raise ValueError("neck_reference_support must be a boolean")
        if type(right_knee_sensing) is not bool:
            raise ValueError("right_knee_sensing must be a boolean")
        if type(right_knee_passive_centering) is not bool or (right_knee_passive_centering and not right_knee_actuation):
            raise ValueError("passive right-knee centering requires the active right-knee joint")
        spring_reference = float(right_knee_spring_reference_rad)
        if not np.isfinite(spring_reference) or (spring_reference != 0.0 and not right_knee_passive_centering):
            raise ValueError("right-knee spring preload requires a finite reference and passive centering")
        if type(pitch_contact_force_sensing) is not bool or (pitch_contact_force_sensing and not right_knee_actuation):
            raise ValueError("pitch contact force sensing requires the two-face right-knee profile")
        if not np.isfinite(pitch_fork_offset_mm) or (pitch_fork_offset_mm and not right_knee_actuation):
            raise ValueError("finite fork offset requires the two-face right-knee profile")
        if not np.isfinite(left_knee_return_offset_rad) or left_knee_return_offset_rad < 0.:
            raise ValueError("left knee return offset must be finite and nonnegative")
        if throttle_balance not in ("single", "opposed"):
            raise ValueError("unknown throttle transmission")
        if throttle_damping not in ("stock", "critical"):
            raise ValueError("unknown passive throttle damping")
        if not np.isfinite(throttle_return_stiffness) or throttle_return_stiffness <= 0.:
            raise ValueError("throttle return stiffness must be finite and positive")
        config = (relax_time_s, rest_gravity_mm_s2, throttle_gap_mm, stick_gap_mm)
        if not np.isfinite(config).all() or min(relax_time_s, throttle_gap_mm, stick_gap_mm) <= 0:
            raise ValueError("cockpit preparation needs finite gravity and positive relaxation and gaps")
        relax_ticks = round(relax_time_s / DT_S)
        if relax_ticks < 1 or not np.isclose(relax_time_s, relax_ticks * DT_S, atol=1e-12, rtol=0):
            raise ValueError("relaxation must occupy a positive integer number of cockpit ticks")

        source = Path(source_xml)
        source_bytes = source.read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != SOURCE_XML_SHA256:
            raise ValueError("FlyMimic XML does not match the pinned author model")
        source_text = source_bytes.decode("utf-8")
        root = ET.fromstring(source_text)
        assets = _source_assets(source, root, Path(asset_manifest) if asset_manifest else None)
        if self.mirrored:
            from .mirrored_foreleg import bilateral
            bilateral(root)
            source_text = ET.tostring(root, encoding="unicode")
        author = mj.MjModel.from_xml_string(source_text, assets)
        relaxed = mj.MjData(author)
        pose_key = _object_id(author, mj.mjtObj.mjOBJ_KEY, "default-pose")
        mj.mj_resetDataKeyframe(author, relaxed, pose_key)
        author.opt.gravity[:] = (0.0, 0.0, rest_gravity_mm_s2)
        relaxed.ctrl.fill(_MUSCLE_REST)
        if muscle_step == "held":
            from .held_muscles import HeldMuscles
            if continuous:
                from .t1_spring import CohortSpring
                preparation = CohortSpring(author)
                # Only this hinge in the source keyframe is replaced. The
                # measured spring does not cover its original angle.
                relaxed.qpos[preparation.position] = preparation.rest_coordinate(author)
            settle = HeldMuscles(author).step
            if continuous:
                for _ in range(relax_ticks):
                    preparation.install(relaxed)
                    try:
                        settle(relaxed)
                    finally:
                        preparation.clear(relaxed)
            else:
                for _ in range(relax_ticks):
                    settle(relaxed)
        else:
            for _ in range(relax_ticks):
                mj.mj_step(author, relaxed)
        self._check_dynamics(relaxed)
        if continuous:
            preparation.install(relaxed)
        try:
            mj.mj_forward(author, relaxed)
        finally:
            if continuous:
                preparation.clear(relaxed)

        if left_knee_return_offset_rad:
            name = "joint_LFTibia_pitch"
            joint_id = _object_id(author, mj.mjtObj.mjOBJ_JOINT, name)
            reference = relaxed.qpos[author.jnt_qposadr[joint_id]] + left_knee_return_offset_rad
            low, high = author.jnt_range[joint_id]
            if not low < reference < high:
                raise ValueError("left knee return reference lies outside the joint range")
            joint = root.find(f".//joint[@name='{name}']")
            joint.set("springref", format(reference, ".17g"))
            joint.set("stiffness", str(RIGHT_KNEE_PASSIVE_CENTERING_STIFFNESS))

        left = _foot_bounds(author, relaxed, _PAIRS[0][1])
        right = _foot_bounds(author, relaxed, _PAIRS[1][1])
        self._pairs = _install_cockpit(root, left, right, (throttle_contact, stick_contact), throttle_gap_mm,
                                      stick_gap_mm, right_foreleg_diagnostics, right_knee_actuation,
                                      neck_reference_support, right_knee_passive_centering, spring_reference,
                                      pitch_fork_offset_mm, throttle_return_stiffness, throttle_damping,
                                      _throttle_frame(author, relaxed, throttle_axis, throttle_gap_mm),
                                      mirrored=self.mirrored)
        if throttle_balance == "opposed":
            # One ideal differential coordinate. Two equal racks m/2 at
            # +q and -q have generalized mass m and zero generalized
            # load from any uniform acceleration. Only +q touches the toe.
            # Cancel only the lumped mass term, before model compilation.
            root.find("./worldbody/body[@name='throttle_slider']").set("gravcomp", "1")
        xml = ET.tostring(root, encoding="unicode")
        digest = hashlib.sha256(b"flymimic-passive-cockpit-v1\0")
        if muscle_step == "held":
            digest.update(b"held-muscles-v1\0")
        digest.update(mj.__version__.encode("ascii") + b"\0")
        digest.update(np.asarray(config, dtype="<f8").tobytes())
        digest.update(xml.encode("utf-8"))
        for name, contents in sorted(assets.items()):
            digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(contents).digest())
        self.model = mj.MjModel.from_xml_string(xml, assets)
        self.t1_spring = None
        if continuous:
            digest.update(b"t1-rest-before-free-relaxation-v1\0")
        if t1_passive!="source":
            # The XML is compiled again after the one-time free-body mount.
            # This instance owns the bias replacement during use.
            from .t1_spring import CohortSpring
            self.t1_spring = CohortSpring(self.model)
            digest.update(repr(self.t1_spring.binding).encode("ascii"))
        self.model_identity = digest.hexdigest()
        self._data = mj.MjData(self.model)
        self._held = HeldMuscles(self.model) if muscle_step == "held" else None
        self._view = mj.MjData(self.model)
        self._state_spec = mj.mjtState.mjSTATE_INTEGRATION
        self._state_size = mj.mj_stateSize(self.model, self._state_spec)
        self._view_buffer = np.empty(self._state_size, dtype=np.float64)
        self._tick = 0
        self._last_counts = (0,) * len(self._pairs)
        self._set_gravity(rest_gravity_mm_s2)
        for index in range(author.njnt):
            name = mj.mj_id2name(author, mj.mjtObj.mjOBJ_JOINT, index)
            joint = self._id(mj.mjtObj.mjOBJ_JOINT, name)
            self._data.qpos[self.model.jnt_qposadr[joint]] = relaxed.qpos[author.jnt_qposadr[index]]
            self._data.qvel[self.model.jnt_dofadr[joint]] = relaxed.qvel[author.jnt_dofadr[index]]
        if author.na != self.model.na:
            raise ValueError("added cockpit actuators changed the author muscle activation state")
        self._data.act[:] = relaxed.act
        self._data.ctrl[:author.nu] = _MUSCLE_REST
        self._muscles = tuple(self._id(mj.mjtObj.mjOBJ_ACTUATOR, name) for name in
                              ("LFTibia_extensor_93932", "LFTibia_flex_93434"))
        self._neck = self._actuator_ids(_NECK_JOINTS)
        self._right_probes = self._actuator_ids(_RIGHT_PROBES) if right_foreleg_diagnostics else ()
        right = (("RFTibia_extensor_93932", "RFTibia_flex_93434")
                 if self.mirrored else _RIGHT_KNEE_MOTORS)
        self._right_muscles = tuple(self._id(mj.mjtObj.mjOBJ_ACTUATOR, name)
                                    for name in right) if right_knee_actuation else ()
        self._proximal = ([self._id(mj.mjtObj.mjOBJ_ACTUATOR, name) for name in PROXIMAL_NAMES]
                          if self.mirrored else [])
        self._throttle_address = self._qpos_address(_THROTTLE_JOINT)
        stick_joints = (None, _STICK_JOINTS[1], None) if right_knee_actuation else _STICK_JOINTS
        self._stick_addresses = tuple(self._qpos_address(name) if name else None for name in stick_joints)
        self._neck_addresses = tuple(self._qpos_address(name) for name in _NECK_JOINTS)
        self._knee_address = self._qpos_address("joint_LFTibia_pitch")
        self._right_knee_address = self._qpos_address(_RIGHT_KNEE)
        # Both readings use identical anatomical landmarks. No sensory drive here.
        self._left_knee_landmarks = ([self._id(mj.mjtObj.mjOBJ_BODY, name) for name in _LEFT_KNEE_LANDMARKS]
                                     if right_knee_sensing else None)
        self._right_knee_landmarks = ([self._id(mj.mjtObj.mjOBJ_BODY, name) for name in _RIGHT_KNEE_LANDMARKS]
                                      if right_knee_sensing else None)
        self._body_ids = tuple(self._id(mj.mjtObj.mjOBJ_BODY, name) for name in ("Thorax", "Head", "LEye", "REye"))
        shapes = (("throttle_pad", "box"), ("stick_stem", "capsule"), ("stick_handle", "box"))
        if right_knee_actuation:
            shapes = (*shapes, ("stick_fork_back", "box"))
        self._control_geoms = tuple((name, shape, self._id(mj.mjtObj.mjOBJ_GEOM, name))
                                    for name, shape in shapes)
        self._pair_ids = tuple(frozenset(self._id(mj.mjtObj.mjOBJ_GEOM, name) for name in pair[1:])
                               for pair in self._pairs)
        self.pitch_contact_force_sensing = pitch_contact_force_sensing
        self._pitch_contact_faces = ({pair: face for face, pair in enumerate(self._pair_ids[1:])}
                                     if pitch_contact_force_sensing else None)
        self._contact_wrench = np.empty(6, dtype=np.float64) if pitch_contact_force_sensing else None
        self._forward(self._data)
        self._check_dynamics(self._data)

    def _forward(self,data):
        if self.t1_spring is not None:
            self.t1_spring.install(data)
        try:
            mj.mj_forward(self.model,data)
        finally:
            if self.t1_spring is not None:
                self.t1_spring.clear(data)

    def _id(self, kind, name: str) -> int:
        return _object_id(self.model, kind, name)

    def _qpos_address(self, name: str) -> int:
        return int(self.model.jnt_qposadr[self._id(mj.mjtObj.mjOBJ_JOINT, name)])

    def _actuator_ids(self, joints: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(self._id(mj.mjtObj.mjOBJ_ACTUATOR, f"cockpit_{joint}_motor") for joint in joints)

    def _set_gravity(self, value: float | Vec3) -> None:
        gravity = np.asarray(value, dtype=np.float64)
        if gravity.ndim == 0:
            gravity = np.array((0.0, 0.0, float(gravity)))
        if gravity.shape != (3,) or not np.isfinite(gravity).all():
            raise ValueError("effective gravity must be a finite Z component or cockpit XYZ vector in mm/s²")
        self.model.opt.gravity[:] = gravity

    @staticmethod
    def _check_dynamics(data) -> None:
        if (any(w.number for w in data.warning) or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()):
            raise RuntimeError("FlyMimic cockpit dynamics became invalid")

    def _count_contacts(self, data) -> tuple[int, ...]:
        observed = [frozenset((contact.geom1, contact.geom2)) for contact in data.contact]
        return tuple(observed.count(pair) for pair in self._pair_ids)

    def _contacts(self, counts) -> tuple[PairContact, ...]:
        return tuple(PairContact(name, (foot, control), count)
                     for (name, foot, control), count in zip(self._pairs, counts))

    def _pitch_contact_forces(self, data) -> PitchContactForces | None:
        if self._pitch_contact_faces is None:
            return None
        front, rear = [], []
        forces = (front, rear)
        for index, contact in enumerate(data.contact):
            face = self._pitch_contact_faces.get(frozenset((contact.geom1, contact.geom2)))
            if face is None:
                continue
            mj.mj_contactForce(self.model, data, index, self._contact_wrench)
            normal = float(self._contact_wrench[0])
            if not math.isfinite(normal):
                raise RuntimeError("non-finite normal force at a pitch contact")
            forces[face].append(max(0.0, normal))
        return tuple(front), tuple(rear)

    @staticmethod
    def _pose(position, rotation) -> Pose:
        return Pose(tuple(float(value) for value in position),
                    tuple(tuple(float(value) for value in row) for row in rotation.reshape(3, 3)))

    def _geom(self, data, name: str, kind: str, index: int) -> ControlGeom:
        size = tuple(float(value) for value in self.model.geom_size[index])
        if kind == "capsule":
            radius, half_segment, _ = size
            size = (radius, radius, half_segment + radius)
        return ControlGeom(name, self._pose(data.geom_xpos[index], data.geom_xmat[index]), size, kind)

    def render_data(self):
        """Coordinates and contact geometry at the current tick, in scratch data."""
        mj.mj_getState(self.model, self._data, self._view_buffer, self._state_spec)
        mj.mj_setState(self.model, self._view, self._view_buffer, self._state_spec)
        self._forward(self._view)
        return self._view

    def observe(self) -> CockpitState:
        data = self.render_data()
        throttle = float(data.qpos[self._throttle_address])
        yaw, pitch, roll = (0.0 if address is None else float(data.qpos[address])
                            for address in self._stick_addresses)
        controls = CockpitControls(float(np.clip(throttle / _THROTTLE_TRAVEL_MM, 0, 1)),
                                   *(float(np.clip(angle / _STICK_TRAVEL_RAD, -1, 1))
                                     for angle in (yaw, pitch, roll)))
        thorax, head, left_eye, right_eye = (self._pose(data.xpos[i], data.xmat[i]) for i in self._body_ids)
        geoms = tuple(self._geom(data, name, kind, i) for name, kind, i in self._control_geoms)
        opening = left_opening = None
        if self._right_knee_landmarks is not None:
            femur, tibia, tarsus = data.xpos[self._right_knee_landmarks]
            proximal, distal = femur - tibia, tarsus - tibia
            opening = knee_opening(proximal,distal)
            femur, tibia, tarsus = data.xpos[self._left_knee_landmarks]
            left_opening = knee_opening(femur - tibia, tarsus - tibia)
        return CockpitState(
            self._tick, float(data.time), throttle, (yaw, pitch, roll), controls,
            float(data.qpos[self._knee_address]), tuple(float(data.qpos[i]) for i in self._neck_addresses),
            thorax, head, left_eye, right_eye, geoms, self._contacts(self._count_contacts(data)),
            self._contacts(self._last_counts), float(data.qpos[self._right_knee_address]), opening,
            self._pitch_contact_forces(data), left_opening,
        )

    def step(self, motors: MotorActivation, effective_gravity_mm_s2: float | Vec3 = 0.0) -> CockpitState:
        """Advance one tick using scalar Z or signed cockpit-frame XYZ gravity."""
        return self._step(motors, effective_gravity_mm_s2, (0.0,) * len(self._right_probes))

    def diagnostic_step(self, motors: MotorActivation, *, right_foreleg: Vec3,
                        effective_gravity_mm_s2: float | Vec3 = 0.0) -> CockpitState:
        """Apply unmapped right coxa torques in (roll, yaw, pitch) order."""
        if not self._right_probes:
            raise ValueError("this cockpit has no diagnostic right foreleg actuators")
        if len(right_foreleg) != len(self._right_probes):
            raise ValueError("right foreleg diagnostic drive requires three normalized torques")
        return self._step(motors, effective_gravity_mm_s2, right_foreleg)

    def _step(self, motors, gravity, right_foreleg) -> CockpitState:
        if not isinstance(motors, MotorActivation):
            raise TypeError("cockpit drive must use MotorActivation with no direct control commands")
        muscles = np.asarray((motors.lf_tibia_extensor, motors.lf_tibia_flexor,
                              motors.rf_tibia_extensor, motors.rf_tibia_flexor), dtype=np.float64)
        signed = np.asarray((motors.neck_yaw, motors.neck_pitch, *right_foreleg), dtype=np.float64)
        if (not np.isfinite(muscles).all() or (muscles < 0).any() or (muscles > 1).any()
                or not np.isfinite(signed).all() or (np.abs(signed) > 1).any()):
            raise ValueError("motor levels must be finite in [0, 1] and signed torques in [-1, 1]")
        if not self._right_muscles and np.any(muscles[2:]):
            raise ValueError("right tibial activation requires the right-knee cockpit profile")
        proximal = np.asarray(motors.proximal, dtype=np.float64)
        if (proximal.shape not in ((0,), (len(self._proximal),))
                or not np.isfinite(proximal).all() or np.any((proximal < 0) | (proximal > 1))):
            raise ValueError("invalid proximal channels or incompatible foreleg geometry")
        self._set_gravity(gravity)
        if self._proximal:
            self._data.ctrl[self._proximal] = (np.maximum(proximal, _MUSCLE_REST)
                                                if proximal.size else _MUSCLE_REST)
        self._data.ctrl[list(self._muscles)] = np.maximum(muscles[:2], _MUSCLE_REST)
        if self._right_muscles:
            self._data.ctrl[list(self._right_muscles)] = (
                np.maximum(muscles[2:], _MUSCLE_REST) if self.mirrored else muscles[2:])
        self._data.ctrl[list(self._neck + self._right_probes)] = signed
        if self.t1_spring is not None:
            self.t1_spring.install(self._data)
        try:
            if self._held is None:
                mj.mj_step(self.model, self._data)
            else:
                self._held.step(self._data)
        finally:
            if self.t1_spring is not None:
                self.t1_spring.clear(self._data)
        self._check_dynamics(self._data)
        self._tick += 1
        self._last_counts = self._count_contacts(self._data)
        return self.observe()

    def snapshot(self) -> CockpitSnapshot:
        mj.mj_getState(self.model, self._data, self._view_buffer, self._state_spec)
        return CockpitSnapshot(self.model_identity, self._tick, tuple(float(value) for value in self.model.opt.gravity),
                               self._view_buffer.astype("<f8", copy=False).tobytes(), self._last_counts)

    def restore(self, snapshot: CockpitSnapshot) -> CockpitState:
        if not isinstance(snapshot, CockpitSnapshot) or snapshot.model_identity != self.model_identity:
            raise ValueError("cockpit snapshot was produced by another model/configuration")
        if (type(snapshot.tick) is not int or snapshot.tick < 0
                or len(snapshot.integration_f64_le) != self._state_size * 8
                or len(snapshot.last_contact_counts) != len(self._pairs)
                or any(type(count) is not int or count < 0 for count in snapshot.last_contact_counts)):
            raise ValueError("invalid cockpit snapshot dimensions, clock, or contact counts")
        values = np.frombuffer(snapshot.integration_f64_le, dtype="<f8").astype(np.float64, copy=True)
        physical_time = snapshot.tick * DT_S
        # mjSTATE_INTEGRATION stores time first. Allow native accumulation
        # error while requiring the exact integer clock separately.
        if not np.isfinite(values).all() or not np.isclose(values[0], physical_time, rtol=1e-10, atol=1e-12):
            raise ValueError("invalid cockpit integration state or inconsistent clock")
        self._set_gravity(snapshot.effective_gravity_mm_s2)
        mj.mj_resetData(self.model, self._data)
        mj.mj_setState(self.model, self._data, values, self._state_spec)
        self._tick = snapshot.tick
        self._last_counts = snapshot.last_contact_counts
        return self.observe()
