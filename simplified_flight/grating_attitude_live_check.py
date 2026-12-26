"""Commission the live attitude instrument through the ordinary optical and capture clocks."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .capture import _PANEL, _Views, write_frame_png
from .cockpit import Cockpit, DT_S, MotorActivation
from .embodied import EmbodiedFlight
from .grating_attitude import GratingAttitudeOptics, GratingDisplay, GratingProgram
from .pitch_bench import PitchBench
from .plant import GRAVITY, RocketPlant


TARGET = (5., 3.)
END_MS = 105
SPLIT_MS = 55


class FrameReceiver:
    def __init__(self):
        self.frame = None
        self.tick = 0

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        if tick != self.tick or eyes.tick > tick or induction:
            raise AssertionError("neutral pilot got an invalid sample")
        self.frame, self.tick = eyes, tick + ticks
        return (MotorActivation(),) * ticks

    def checkpoint(self):
        return self.tick

    def restore(self, state):
        self.frame, self.tick = None, state


def _cockpit(body, assets):
    return Cockpit(body, asset_manifest=assets, rest_gravity_mm_s2=-1000 * GRAVITY,
                   right_knee_actuation=True, neck_reference_support=True)


def make_flight(body, assets, program, *, pilot=None, initial_deg=-2., rate_deg_s=75.):
    bench = PitchBench(math.radians(initial_deg))
    bench.velocity = math.radians(rate_deg_s)
    return EmbodiedFlight(bench, _cockpit(body, assets), FrameReceiver() if pilot is None else pilot,
                          TARGET, attitude_grating=program)


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _check_advance(flight, end_ms, frames):
    time_ms = flight.plant.state().time * 1000
    center = flight.optics
    state = center.display.state
    offset = state.offset_deg
    max_phase_error = 0.

    def capture(plant, cockpit, eyes):
        state = center.display.state
        if state.time_ms != eyes.tick * (DT_S * 1000):
            raise AssertionError("capture did not see the eye's phase")
        mask = center.coverage(cockpit.observe().right_eye)
        if not mask.any():
            raise AssertionError("panel was outside the real right-eye field")
        if state.program.blank and not (eyes.right_rgb[mask] == .5).all():
            raise AssertionError("blank control still drew a grating")
        frames.append((eyes, {
            "tick": eyes.tick, "phase_deg": state.offset_deg, "speed_deg_s": state.speed_deg_s,
            "pitch_deg": math.degrees(plant.pitch_rad), "right_aperture_pixels": int(mask.sum()),
            "applied": plant.state().applied,
            "left_rgb_sha256": _digest(eyes.left_rgb), "right_rgb_sha256": _digest(eyes.right_rgb),
        }))

    while time_ms < end_ms:
        pitch = math.degrees(flight.plant.pitch_rad)
        polarity = state.program.polarity
        dt = flight.plant.dt
        offset = (offset + dt * polarity * max(-30., min(30., pitch * 30. / 18.))) % 30.
        _, body = flight.advance(capture=capture)
        state = center.display.state
        time_ms = body.tick * (DT_S * 1000)
        new_pitch = math.degrees(flight.plant.pitch_rad)
        expected_speed = polarity * max(-30., min(30., new_pitch * 30. / 18.))
        max_phase_error = max(max_phase_error, abs(math.remainder(state.offset_deg - offset, 30.)))
        if (state.time_ms != time_ms or abs(state.speed_deg_s - expected_speed) > 1e-12 or
                max_phase_error > 1e-11 or flight.pilot.frame is not flight.eyes):
            raise AssertionError("instrument or pilot diverged from the physical clock")
    return max_phase_error


def _capture_rocket(body, assets, program, path):
    rocket = RocketPlant()
    # Commission the recorder from a real, tilted airborne initial condition.
    # This detached fixture does not modify the PitchBench or issue commands.
    half_pitch = math.radians(12.) / 2
    rocket._data.qpos[:7] = (0., 0., 4., math.cos(half_pitch), 0., math.sin(half_pitch), 0.)
    rocket._data.qvel[:] = 0.
    mujoco.mj_step1(rocket.model, rocket._data)
    rocket._support, rocket._strike = rocket._contacts(rocket._data)
    flight = EmbodiedFlight(rocket, _cockpit(body, assets), FrameReceiver(), TARGET, attitude_grating=program)
    sample = None

    def capture(plant, cockpit, eyes):
        nonlocal sample
        if eyes.tick != flight.eye_ticks:
            return
        sample = write_frame_png(path, plant, cockpit, eyes, target_xy=TARGET, optics=flight.optics,
                                 label="DIAGNOSTIC | live optics and capture, neutral pilot")
        with np.load(path.with_suffix(".eyes.npz"), allow_pickle=False) as sidecar:
            for eye in ("left_rgb", "right_rgb"):
                if sidecar[eye].tobytes() != getattr(eyes, eye).tobytes():
                    raise AssertionError("saved eye pixels differ from the actual exposure")
        actual = flight.optics
        state = actual.display.state
        blank_program = replace(program, blank=True)
        blank_display = GratingDisplay(blank_program)
        blank_display.restore(replace(state, program=blank_program))
        blank_scene = GratingAttitudeOptics(actual.center, actual.center + actual.reference,
                                             blank_display, placement=actual.placement)
        views = _Views(plant, cockpit, TARGET, blank_scene)
        data = cockpit.render_data()
        blank = np.asarray(views._side_shoulder(plant.state(), views.cockpit_geometry.world(data), data))
        from PIL import Image
        with Image.open(path) as image:
            width, height = _PANEL
            panel = np.asarray(image.crop((width, 42 + height, width * 2, 42 + height * 2)))
        differences = int((panel != blank).any(axis=2).sum())
        if differences < 100 or sample["attitude_grating"]["offset_deg"] == 0.:
            raise AssertionError("shoulder camera did not see the moving face")
        sample["shoulder_pixels_distinct_from_matched_blank"] = differences

    while rocket.state().tick <= 4:
        flight.advance(capture=capture)
    if sample is None:
        raise AssertionError("RocketPlant failed to publish the second scheduled exposure")
    return sample


def run(body, assets, capture_frame=None):
    program = GratingProgram(start_phase_deg=70.)
    variant = {"active": program, "opposite": replace(program, polarity=-1),
               "blank": replace(program, blank=True)}
    frames, phase_errors = {}, {}
    for name, config in variant.items():
        flight = make_flight(body, assets, config)
        frames[name] = []
        phase_errors[name] = _check_advance(flight, SPLIT_MS, frames[name])
        if name == "active":
            saved = flight.checkpoint()
        phase_errors[name] = max(phase_errors[name], _check_advance(flight, END_MS, frames[name]))
        if name == "active":
            terminal = flight.checkpoint()

    expected_ticks = list(range(0, round(END_MS / (DT_S * 1000)), 200))
    if any([row["tick"] for _, row in rows] != expected_ticks for rows in frames.values()):
        raise AssertionError("wrong 20-ms exposure cadence")
    for active, opposite, blank in zip(frames["active"], frames["opposite"], frames["blank"]):
        a, o, b = active[1], opposite[1], blank[1]
        if (a["pitch_deg"] != o["pitch_deg"] or a["pitch_deg"] != b["pitch_deg"] or
                a["applied"] != o["applied"] or a["applied"] != b["applied"] or
                abs(math.remainder(a["phase_deg"] + o["phase_deg"], 30.)) > 1e-11 or
                a["phase_deg"] != b["phase_deg"]):
            raise AssertionError("polarity and blank controls changed the physical trajectory")
    active_rows = [row for _, row in frames["active"]]
    if (not active_rows[0]["speed_deg_s"] < 0 < active_rows[-1]["speed_deg_s"] or
            active_rows[0]["right_rgb_sha256"] != frames["opposite"][0][1]["right_rgb_sha256"] or
            any(a["right_rgb_sha256"] == o["right_rgb_sha256"] for (_, a), (_, o) in
                zip(frames["active"][1:], frames["opposite"][1:]))):
        raise AssertionError("moving pixels failed to expose attitude or polarity reversal")

    child = make_flight(body, assets, program)
    for bad, message in ((replace(saved, attitude_grating=replace(saved.attitude_grating,
                            state=replace(saved.attitude_grating.state, time_ms=SPLIT_MS + 1))),
                          "misaligned grating clock"),
                         (replace(saved, attitude_grating=replace(saved.attitude_grating,
                            state=replace(saved.attitude_grating.state, program=variant["opposite"]))),
                          "incompatible diagnostic instrument checkpoint")):
        try:
            child.restore(bad)
        except ValueError as error:
            if message not in str(error) or child.plant.state().tick != 0 or child.cockpit.observe().tick != 0:
                raise
        else:
            raise AssertionError("incompatible grating snapshot was accepted")
    child.restore(saved)
    restored = []
    _check_advance(child, END_MS, restored)
    selected = [row for _, row in frames["active"] if row["tick"] > saved.body.tick]
    if [row for _, row in restored] != selected or child.checkpoint().attitude_grating != terminal.attitude_grating:
        raise AssertionError("resumed phase or binocular samples differ from the continuous run")
    default = make_flight(body, assets, None)
    default.advance()
    if default.checkpoint().attitude_grating is not None:
        raise AssertionError("default layout saved an active grating state")
    capture = _capture_rocket(body, assets, program, capture_frame) if capture_frame is not None else None
    return {"scope": "physical PitchBench, FlyMimic and optical instrument, neutral pilot",
            "mujoco": mujoco.__version__, "exposure_ticks": expected_ticks,
            "split_ms": SPLIT_MS, "split_phase_deg": saved.attitude_grating.state.offset_deg,
            "split_speed_deg_s": saved.attitude_grating.state.speed_deg_s,
            "resume_exact_rgb_ticks": [row["tick"] for _, row in restored],
            "max_phase_error_deg": phase_errors, "clock_and_program_restore_rejected": True,
            "arms": {name: [row for _, row in rows] for name, rows in frames.items()},
            "rocket_capture": capture}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capture-frame", type=Path)
    args = parser.parse_args()
    result = run(args.body, args.assets, args.capture_frame)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "arms"}))
