"""Qualify the physical attitude display on the unchanged projected VS fixture."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from . import vs_population_check as vs
from .cockpit import Cockpit, DT_S
from .diagnostic import rotation
from .embodied import EmbodiedFlight
from .flight_vision import _EyeSampler
from .grating_attitude import GratingAttitudeOptics, GratingDisplay, GratingProgram, MAX_SPEED_DEG_S, PERIOD_DEG
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .vs_cockpit_pose_check import NeutralPilot, TARGET_XY, TAU_MS, accepted_population


EXPOSURE_MS = 20
SETTLE_TICKS = 1200
DURATION_MS = 1000
WINDOWS = {"early": (1050, 1100), "cycle": (1000, 2000)}
POSITIONS = (0, 18, -18)


def physical_poses(source, manifest):
    body = Cockpit(source, asset_manifest=manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_actuation=True, neck_reference_support=True)
    initial = body.snapshot()
    initial_pose = body.observe()
    neutral_center = np.mean([initial_pose.left_eye.position_mm, initial_pose.right_eye.position_mm], axis=0)
    entries = {}
    for pitch in POSITIONS:
        body.restore(initial)
        flight = EmbodiedFlight(PitchBench(math.radians(pitch)), body, NeutralPilot(), TARGET_XY,
                                side_attitude_panel=True)
        for _ in range(SETTLE_TICKS):
            pose = body.step(NeutralPilot.command, effective_gravity_mm_s2=flight.gravity)
        entries[pitch] = flight, pose
    return neutral_center, initial_pose.right_eye.position_mm, entries


def coverage(optics, eye, sampler, population):
    mask = optics.coverage(eye)
    taps = mask[sampler.rows, sampler.columns]
    fraction = (taps * sampler.weights).sum(axis=1)
    # Interpolation taps with exactly zero weight do not contribute any pixels.
    full = np.all(taps | (sampler.weights == 0.), axis=1)
    polarity, lower, upper = population[0].T
    stats = {"panel_pixels": int(mask.sum()), "sampled_rays_total": len(full),
             "sampled_rays_fully_on_face": int(full.sum()),
             "sampled_rays_partly_on_face": int(np.count_nonzero((fraction > 0) & ~full))}
    for bit, name in ((0, "off"), (1, "on")):
        selected = polarity == bit
        stats[name] = {"pairs_total": int(selected.sum()),
                       "pairs_both_taps_fully_on_face": int((selected & full[lower] & full[upper]).sum()),
                       "pairs_both_taps_have_any_face_weight": int(
                           (selected & (fraction[lower] > 0.) & (fraction[upper] > 0.)).sum())}
    return stats


def _image(flight, pose, craft, time_ms):
    return flight._render_eye_frame(
        replace(craft, tick=time_ms // 5, time=time_ms / 1000.),
        replace(pose, tick=round(time_ms / 1000. / DT_S)))


def panel_trajectory(flight, pose, center, eye_reference, sampler, program, placement, *, verify_restore=False):
    display = GratingDisplay(program)
    flight.optics = GratingAttitudeOptics(center, eye_reference, display, placement)
    craft = flight.plant.state()
    craft_rotation = rotation(craft.quaternion)
    pitch = math.atan2(craft_rotation[0, 2], craft_rotation[2, 2])
    images, sampled, speeds = [], [], []
    previous_state = None
    for relative_ms in range(0, DURATION_MS, EXPOSURE_MS):
        time_ms = vs.BASELINE_MS + relative_ms
        display.advance(time_ms, pitch, enabled=True)
        frame = _image(flight, pose, craft, time_ms)
        if verify_restore and relative_ms == 120:
            expected_state = display.state
            display.restore(previous_state)
            display.advance(time_ms, pitch, enabled=True)
            replay = _image(flight, pose, craft, time_ms)
            if (expected_state != display.state or frame.left_rgb.tobytes() != replay.left_rgb.tobytes() or
                    frame.right_rgb.tobytes() != replay.right_rgb.tobytes()):
                raise AssertionError("restoring the instrument phase changed the same optical exposure")
        images.append(sha256(frame.right_rgb).digest())
        sampled.append(1. - 2. * sampler.sample(frame.right_rgb))
        speeds.append(display.state.speed_deg_s)
        previous_state = display.state
    if verify_restore:
        t = vs.BASELINE_MS + DURATION_MS
        display.advance(t, 0., enabled=True)
        stopped = display.state
        display.advance(t + EXPOSURE_MS, 0., enabled=True)
        if stopped.speed_deg_s != 0. or stopped.offset_deg != display.state.offset_deg:
            raise AssertionError("the grating continues to move at zero pitch")
    frames = np.asarray(sampled)
    return frames, {"frames_changed": len(set(images)), "speed_deg_s": speeds[0],
                    "first_right_rgb_sha256": images[0].hex(), "last_right_rgb_sha256": images[-1].hex()}


def _voltage(frames, population, *, baseline_frame=None):
    if len(frames) * EXPOSURE_MS != DURATION_MS:
        raise ValueError("not a one-cycle exposure sequence")
    held = np.repeat(frames[:1] if baseline_frame is None else baseline_frame, vs.BASELINE_MS, axis=0)
    contrast = np.concatenate((held, np.repeat(frames, EXPOSURE_MS, axis=0)))
    e, i = vs.drives(contrast, population, TAU_MS)
    return vs.vs_voltage(e, i, vs.FIXED_RATIO)


def effects(voltage, baseline):
    delta = voltage - baseline
    return {name: float(delta[a:b].mean()) for name, (a, b) in WINDOWS.items()}


def full_field(rays, population, phase):
    # Resample the parent's same grating to the actual instrument cadence.
    full = {name: values[::EXPOSURE_MS] for name, values in vs.frames(rays, phase).items()}
    np.testing.assert_array_equal(full["up"][0], full["down"][0])
    np.testing.assert_allclose(full["up"].mean(axis=0), full["down"].mean(axis=0), atol=1e-14, rtol=0.)
    held = _voltage(full["held"], population)
    return {name: effects(_voltage(full[name], population), held) for name in ("up", "down")}


def _passes(row, sign):
    return all(sign * value >= vs.V_FLOOR for value in row.values())


def check(source, manifest, bundle, parent, *, placement="side", geometry_only=False):
    if mujoco.__version__ != "3.14.0":
        raise ValueError("this diagnostic uses the pinned FlyMimic/MuJoCo 3.14.0 fixture")
    clock = time.monotonic()
    rays, population, parent_sha = accepted_population(bundle, parent)
    sampler = _EyeSampler(rays, vs.SHAPE)
    center, reference, poses = physical_poses(source, manifest)
    geometry = {}
    marker = GratingDisplay(GratingProgram(0.))
    optics = GratingAttitudeOptics(center, reference, marker, placement)
    for pitch, (_, pose) in poses.items():
        geometry[str(pitch)] = coverage(optics, pose.right_eye, sampler, population)
    result = {"scope": "FlyMimic held immersion with a physical moving panel and frozen projected VS only",
              "source_body_sha256": sha256(source.read_bytes()).hexdigest(), "parent_vs_sha256": parent_sha,
              "cockpit_model_identity": poses[0][0].cockpit.model_identity,
              "frozen_retinal_rays": len(rays), "wavelength_deg": PERIOD_DEG, "speed_deg_s": MAX_SPEED_DEG_S,
              "exposure_ms": EXPOSURE_MS, "settled_pose_ticks": SETTLE_TICKS, "placement": placement,
              "geometry": geometry, "zero_motor_drive": True}
    if not geometry_only:
        rows = {}
        for phase in vs.PHASES:
            full = full_field(rays, population, phase)
            row = {"full_field": full}
            for pitch, (flight, pose) in poses.items():
                marker_configs = {"stationary": GratingProgram(phase, 0),
                                  "driven": GratingProgram(phase, 1),
                                  "blank": GratingProgram(phase, 0, True)}
                if pitch == 18:
                    marker_configs["swapped"] = GratingProgram(phase, -1)
                data = {name: panel_trajectory(flight, pose, center, reference, sampler, program, placement,
                                                verify_restore=(phase == 0 and pitch == 18 and name == "driven"))
                        for name, program in marker_configs.items()}
                held = _voltage(data["stationary"][0], population)
                for name in ("driven", "swapped"):
                    if name in data:
                        np.testing.assert_array_equal(data[name][0][0], data["stationary"][0][0])
                if pitch == 0:
                    np.testing.assert_array_equal(data["driven"][0], data["stationary"][0])
                elif not math.isclose(data["driven"][1]["speed_deg_s"], math.copysign(MAX_SPEED_DEG_S, pitch)):
                    raise AssertionError("the optical instrument had the wrong speed for held pitch")
                measurements = {
                    name: {**provenance, "vs_delta_mv": effects(_voltage(array, population), held)}
                    for name, (array, provenance) in data.items()
                }
                blank_transition = _voltage(data["blank"][0], population, baseline_frame=data["stationary"][0][:1])
                measurements["stationary_to_blank"] = {
                    "vs_delta_mv": effects(blank_transition, held),
                    "max_abs_first_50ms_mv": float(np.max(np.abs(
                        (blank_transition - held)[vs.BASELINE_MS:vs.BASELINE_MS + 50])))}
                if pitch == 18:
                    measurements["phase_reversal_max_mean_contrast_error"] = float(np.max(np.abs(
                        data["driven"][0].mean(axis=0) - data["swapped"][0].mean(axis=0))))
                row[str(pitch)] = measurements
            rows[str(phase)] = row
        result.update({"phases": rows, "sign_floor_mv": vs.V_FLOOR, "lag_ms": TAU_MS,
                       "engineering_ratio": vs.FIXED_RATIO,
                       "full_field_cadence_pass": all(_passes(row["full_field"]["up"], -1)
                                                      and _passes(row["full_field"]["down"], 1)
                                                      for row in rows.values()),
                       "panel_pass": all(_passes(row["18"]["driven"]["vs_delta_mv"], -1)
                                         and _passes(row["-18"]["driven"]["vs_delta_mv"], 1)
                                         and _passes(row["18"]["swapped"]["vs_delta_mv"], 1)
                                         and all(abs(v) < vs.V_FLOOR for pitch in POSITIONS
                                                 for v in row[str(pitch)]["blank"]["vs_delta_mv"].values())
                                         for row in rows.values()),
                       "instrument_phase_restore_exact": True, "stops_from_motion_at_zero": True})
    result["wall_s"] = time.monotonic() - clock
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "bundle", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--placement", choices=("side", "front_oblique"), default="side")
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    report = check(args.source, args.manifest, args.bundle, args.parent, placement=args.placement,
                   geometry_only=args.geometry_only)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
