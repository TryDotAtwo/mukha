"""Opt-in, optics-only moving-grating instrument for the cabin."""

from dataclasses import dataclass
import math

import numpy as np

from .optics import CockpitOptics


PERIOD_DEG = 30.
REFERENCE_PITCH_DEG = 18.
MAX_SPEED_DEG_S = 30.
# The frozen sampler is centered at -20° azimuth and spans ±30° azimuth
# and ±38° elevation. Reserve 8°/9° for measured head shifts and interpolation.
# This aperture is set by ray geometry before a VS response is inspected.
OBLIQUE_DISTANCE_MM = 1.
OBLIQUE_FORWARD = np.array([math.cos(math.radians(20)), -math.sin(math.radians(20)), 0.])
OBLIQUE_HORIZONTAL = np.array([-OBLIQUE_FORWARD[1], OBLIQUE_FORWARD[0], 0.])
OBLIQUE_HALF_WIDTH_MM = OBLIQUE_DISTANCE_MM * math.tan(math.radians(38.))
OBLIQUE_HALF_HEIGHT_MM = (OBLIQUE_DISTANCE_MM * math.tan(math.radians(47.)) /
                         math.cos(math.radians(38.)))


@dataclass(frozen=True, slots=True)
class GratingProgram:
    start_phase_deg: float
    polarity: int = 1
    blank: bool = False
    local_mark: bool = False
    indexed_mark: bool = False
    rate_mark: bool = False
    pitch_mark_gain: float = .6

    def __post_init__(self):
        if (not 0 <= self.start_phase_deg < 360 or type(self.polarity) is not int or
                self.polarity not in (-1, 0, 1) or type(self.blank) is not bool
                or type(self.local_mark) is not bool or type(self.indexed_mark) is not bool
                or type(self.rate_mark) is not bool or (self.indexed_mark and not self.local_mark)
                or (self.rate_mark and not self.indexed_mark)
                or not math.isfinite(self.pitch_mark_gain) or self.pitch_mark_gain <= 0):
            raise ValueError("invalid diagnostic grating program")


@dataclass(frozen=True, slots=True)
class GratingState:
    program: GratingProgram
    time_ms: float
    offset_deg: float
    speed_deg_s: float


@dataclass(frozen=True, slots=True)
class GratingSnapshot:
    state: GratingState
    placement: str
    mount_mm: tuple[float, ...]


class GratingDisplay:
    """Advance the instrument clock once, independent of who renders its face."""

    def __init__(self, program):
        if not isinstance(program, GratingProgram):
            raise ValueError("expected a grating program")
        self.state = GratingState(program, 0, 0., 0.)

    def advance(self, time_ms, pitch_rad, *, enabled):
        previous = self.state
        if (type(time_ms) not in (int, float) or not math.isfinite(time_ms) or
                time_ms < previous.time_ms or
                not math.isfinite(pitch_rad) or type(enabled) is not bool):
            raise ValueError("invalid diagnostic instrument time or attitude")
        elapsed_s = (time_ms - previous.time_ms) / 1000.
        offset = (previous.offset_deg + elapsed_s * previous.speed_deg_s) % PERIOD_DEG
        fraction = max(-1., min(1., math.degrees(pitch_rad) / REFERENCE_PITCH_DEG))
        speed = previous.program.polarity * MAX_SPEED_DEG_S * fraction if enabled else 0.
        self.state = GratingState(previous.program, time_ms, offset, speed)

    def validate(self, checkpoint):
        if (not isinstance(checkpoint, GratingState) or checkpoint.program != self.state.program or
                type(checkpoint.time_ms) not in (int, float) or
                not math.isfinite(checkpoint.time_ms) or checkpoint.time_ms < 0 or
                not 0 <= checkpoint.offset_deg < PERIOD_DEG or
                not abs(checkpoint.speed_deg_s) <= MAX_SPEED_DEG_S):
            raise ValueError("incompatible diagnostic instrument checkpoint")

    def restore(self, checkpoint):
        self.validate(checkpoint)
        self.state = checkpoint


class GratingAttitudeOptics(CockpitOptics):
    """Render a physical grating aperture with ordinary scene occlusion."""

    ALTIMETER_Y_OFFSET_MM = 1.28

    def __init__(self, neutral_eye_center_mm, reference_right_eye_mm, display, placement="side", *,
                 front_altimeter=False, wide_altimeter=False, indexed_altimeter=False, altimeter_start_s=0.):
        super().__init__(neutral_eye_center_mm, side_attitude_panel=True, front_altimeter=front_altimeter,
                         wide_altimeter=wide_altimeter, indexed_altimeter=indexed_altimeter,
                         altimeter_start_s=altimeter_start_s)
        if front_altimeter:
            # The joint layout needs a view below the panels during approach.
            self.FRONT_WINDOW_BOTTOM_MM = -3.2
        self.reference = np.asarray(reference_right_eye_mm, dtype=np.float64) - self.center
        self.display = display
        self.placement = placement
        if (self.reference.shape != (3,) or not np.isfinite(self.reference).all() or
                self.reference[1] <= self.SIDE_ATTITUDE_Y or placement not in ("side", "front_oblique")):
            raise ValueError("reference eye must face the instrument from inside the cabin")

    @property
    def grating_center_mm(self):
        if self.placement == "side":
            return self.side_attitude_center_mm
        return self.center + self.reference + OBLIQUE_DISTANCE_MM * OBLIQUE_FORWARD

    def checkpoint(self):
        mount = tuple(map(float, (*self.center, *self.reference)))
        return GratingSnapshot(self.display.state, self.placement, mount)

    def validate(self, checkpoint, time_ms):
        expected = self.checkpoint()
        if (not isinstance(checkpoint, GratingSnapshot) or checkpoint.placement != expected.placement or
                checkpoint.mount_mm != expected.mount_mm):
            raise ValueError("checkpoint has a different grating mount")
        self.display.validate(checkpoint.state)
        if checkpoint.state.time_ms != time_ms:
            raise ValueError("checkpoint has a misaligned grating clock")

    def grating_intersection(self, origin, rays, front_hits, front_distance):
        if self.placement == "side":
            return self.side_attitude_intersection(origin, rays, front_hits, front_distance)
        direction = rays @ OBLIQUE_FORWARD
        depth = OBLIQUE_DISTANCE_MM - float((origin - self.reference) @ OBLIQUE_FORWARD)
        towards = (direction > 1e-8) & (depth > 0.)
        distance = np.divide(depth, direction, out=np.zeros_like(front_distance), where=towards)
        hits_before_front = towards & (~front_hits | (distance < front_distance))
        surface = origin - self.reference + rays * distance[..., None]
        horizontal = surface @ OBLIQUE_HORIZONTAL
        half_height = .30 if self.front_altimeter and self.display.state.program.indexed_mark else OBLIQUE_HALF_HEIGHT_MM
        face = (hits_before_front & (np.abs(horizontal) < OBLIQUE_HALF_WIDTH_MM) &
                (np.abs(surface[..., 2]) < half_height))
        return face, distance

    def coverage(self, eye):
        origin, rays = self._eye_rays(eye.position_mm, eye.rotation)
        return self.grating_intersection(origin, rays, *self.front_intersection(origin, rays))[0]

    def _side_attitude(self, out, origin, rays, front_hits, front_distance, pitch_rad, pitch_rate_rad_s):
        face, distance = self.grating_intersection(origin, rays, front_hits, front_distance)
        state = self.display.state
        if state.program.blank:
            out[face] = .5
            return
        surface = origin + distance[face, None] * rays[face]
        relative = surface - self.reference
        elevation = np.degrees(np.arctan2(relative[:, 2], np.hypot(relative[:, 0], relative[:, 1])))
        if state.program.local_mark:
            azimuth = np.degrees(np.arctan2(relative @ OBLIQUE_HORIZONTAL, relative @ OBLIQUE_FORWARD))
            if state.program.indexed_mark:
                # Both marks are painted on the same occluded instrument face.
                offset = np.clip(state.program.pitch_mark_gain * math.degrees(pitch_rad), -10.8, 10.8)
                offset *= state.program.polarity
                moving = (np.abs(azimuth) < 3.) & (np.abs(elevation - offset) < 3.)
                zero = (np.abs(azimuth - 9.) < 3.) & (np.abs(elevation) < 3.)
                paint = np.full((len(elevation), 3), .5)
                paint[moving] = (.9, .1, .1)
                paint[zero] = (.1, .9, .1)
                if state.program.rate_mark:
                    # ±0.5°/s spans ±9° on the instrument face.
                    rate_offset = 18. * np.clip(math.degrees(pitch_rate_rad_s), -.5, .5)
                    rate = (np.abs(azimuth + 9.) < 3.) & (np.abs(elevation - rate_offset) < 3.)
                    paint[rate] = (.1, .9, .9)
                out[face] = paint
                return
            offset = (state.offset_deg + PERIOD_DEG / 2) % PERIOD_DEG - PERIOD_DEG / 2
            inside = (np.abs(azimuth) < 4.4) & (np.abs(elevation - offset) < 4.4)
            out[face] = np.where(inside, 0., .5)[:, None]
            return
        phase = (elevation - state.offset_deg) * (360. / PERIOD_DEG) + state.program.start_phase_deg
        out[face] = (.5 + .5 * np.sin(np.radians(phase)))[:, None]
