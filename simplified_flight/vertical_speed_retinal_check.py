"""Isolate the speed-gauge raster at the identified R1–R6 input boundary."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .altimeter_motion_input import indexed_altimeter_drive
from .cockpit import DT_S
from .diagnostic import rotation
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .grating_attitude import GratingAttitudeOptics, GratingDisplay, GratingProgram
from .local_mark_motion import indexed_mark_error_pixels
from .mission import TARGETS
from .plant import RocketPlant
from .resident_proprio_throttle_check import PERTURBATION_RAD, perturbed_body


def clamped_speed_frames(body, assets, conditions):
    """Render fixed-pose speed-gauge exposures at the same physical instant."""
    cockpit, _ = perturbed_body(body, assets, throttle_contact=True, right_pitch_controls=True,
                                left_knee_return_offset_rad=PERTURBATION_RAD, throttle_return_stiffness=.25)
    seated = cockpit.observe()
    eye_pair = (seated.left_eye, seated.right_eye)
    center = np.mean([eye.position_mm for eye in eye_pair], axis=0)
    display = GratingDisplay(GratingProgram(0., local_mark=True, indexed_mark=True, pitch_mark_gain=2.4))
    optics = GratingAttitudeOptics(center, seated.right_eye.position_mm, display, placement="front_oblique",
                                   front_altimeter=True, wide_altimeter=True, indexed_altimeter=True,
                                   altimeter_start_s=2.)
    plant = RocketPlant()
    origin = plant.state()
    time = 3.
    transform = rotation(origin.quaternion)
    display.advance(time * 1000, float(np.arctan2(transform[0, 2], transform[2, 2])), enabled=True)

    def exposure(speed, height):
        position = (*origin.position[:2], origin.position[2] + height - origin.foot_clearance)
        craft = replace(origin, tick=round(time / plant.dt), time=time, position=position,
                        velocity=(0., 0., speed), support_mask=0, foot_clearance=height)
        images = [optics.frame(craft=craft, craft_rotation=transform, target_xy=TARGETS["left"],
                               eye_origin_mm=eye.position_mm, eye_rotation=eye.rotation) for eye in eye_pair]
        return EyeFrame(round(time / DT_S), *images)

    return tuple(exposure(speed, height) for speed, height in conditions)


def run(body, assets, retina, body_ids):
    vision = FlightVision.from_files(retina, body_ids)
    clearance = .25
    frames = clamped_speed_frames(body, assets, ((-1., clearance), (1., clearance), (-1., .75)))

    def project(frame):
        indices, values = vision.project(frame)
        indexed = {"height": indexed_altimeter_drive(frame.right_rgb),
                   "pitch_error_px": indexed_mark_error_pixels(frame.right_rgb)}
        return (frame.left_rgb, frame.right_rgb), indices, values, indexed

    fall, rise, height_control = map(project, frames)
    np.testing.assert_array_equal(fall[1], rise[1])
    np.testing.assert_array_equal(fall[1], height_control[1])
    names = ("left", "right")
    pixel_counts = dict(zip(names, (int(np.count_nonzero(np.any(a != b, axis=-1)))
                                    for a, b in zip(fall[0], rise[0], strict=True)), strict=True))
    delta = rise[2] - fall[2]
    changed = [{"body_id": int(vision.body_ids[j]), "side": "left" if vision._left[j] else "right",
                "fall_mv_per_tick": float(fall[2][j]), "rise_mv_per_tick": float(rise[2][j]),
                "rise_minus_fall_mv_per_tick": float(delta[j])} for j in np.flatnonzero(delta)]
    if fall[3] != rise[3]:
        raise AssertionError("the matched speed pair changed an existing indexed channel")
    if fall[3]["height"] == height_control[3]["height"]:
        raise AssertionError("the height positive control did not reach the indexed channel")
    return {
        "scope": "One upright seated optical exposure per clamped render state; no neural or vehicle ticks.",
        "method": "Same camera poses, target, time, height and grating state. Change only vertical speed at the renderer. "
                  "A separate height control checks that the installed index is visible.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "body_xml_sha256": sha256(body.read_bytes()).hexdigest(),
        "body_asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "retina": vision.metadata(), "retina_identity": vision.identity,
        "exposure_time_s": frames[0].tick * DT_S, "held_clearance_m": clearance, "fall_rise_speed_mps": [-1., 1.],
        "changed_speed_pixels": pixel_counts, "changed_retinal_inputs": changed,
        "speed_rendered": any(pixel_counts.values()), "speed_reaches_r16_adapter": bool(changed),
        "indexed_fall": fall[3], "indexed_rise": rise[3], "indexed_at_075_m": height_control[3],
        "height_control_changed_r16_inputs": int(np.count_nonzero(height_control[2] != fall[2])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("body", "assets", "retina", "body-ids", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets, args.retina, args.body_ids)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
