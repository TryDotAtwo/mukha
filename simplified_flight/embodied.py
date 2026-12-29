"""Fixed-clock connection between a sensory pilot, physical cockpit and vehicle."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .cockpit import DT_S, PitchContactForces
from .diagnostic import rotation
from .grating_attitude import GratingAttitudeOptics, GratingDisplay, GratingSnapshot
from .optics import CockpitOptics, SpectralSpot
from .plant import GRAVITY


@dataclass(frozen=True)
class EyeFrame:
    tick: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    left_spectral: np.ndarray | None = None
    right_spectral: np.ndarray | None = None
    facet_rgb: np.ndarray | None = None
    facet_id: str | None = None
    photon_packet: object | None = None


@dataclass(frozen=True)
class Observation:
    eyes: EyeFrame
    left_knee_rad: float
    neck_rad: tuple[float, float]
    temperature_c: float
    right_knee_rad: float | None = None
    right_knee_opening_rad: float | None = None
    pitch_contact_normal_force_model_units: PitchContactForces | None = None
    left_knee_opening_rad: float | None = None


@dataclass(frozen=True)
class FlightSnapshot:
    target_xy: tuple[float, float]
    plant: dict
    body: object
    pilot: object
    eyes: EyeFrame
    effective_gravity_mm_s2: tuple[float, float, float]
    neural_start_tick: int = 0
    side_attitude_panel: bool = False
    spectral_spot: SpectralSpot | None = None
    attitude_grating: GratingSnapshot | None = None
    front_altimeter: bool = False
    altimeter_dither: bool = False
    wide_altimeter: bool = False
    altimeter_tape: bool = False
    indexed_altimeter: bool = False
    altimeter_start_s: float = 0.
    eye_origin: str = 'body'


class EmbodiedFlight:
    """Run all three clocks together, applying only measured stick and slide position.

    A tick pilot consumes Observation and returns MotorActivation. A pilot that
    uses only held eye/temperature inputs can provide advance_held and return
    one causal motor command per neural tick. Optical exposures last 20 ms.
    Physical controls and proper acceleration are sampled at vehicle steps.
    """

    def __init__(self, plant, cockpit, pilot, target_xy, *, neural_start_tick=0, side_attitude_panel=False,
                 spectral_spot=None, attitude_grating=None, front_altimeter=False, altimeter_dither=False,
                 wide_altimeter=False, altimeter_tape=False, indexed_altimeter=False, altimeter_start_s=0.,
                 eye_origin='body', facet_sensor=None):
        if type(neural_start_tick) is not int or neural_start_tick < 0:
            raise ValueError("invalid absolute neural start tick")
        self.plant, self.cockpit, self.pilot = plant, cockpit, pilot
        self.neural_start_tick = neural_start_tick
        if eye_origin not in ('body','eye_mass'):
            raise ValueError('unrecognized eye origin')
        if facet_sensor is not None and (eye_origin!='eye_mass' or attitude_grating is not None
                                        or spectral_spot is not None):
            raise ValueError('facet optics require the physical RGB instrument and eye mass reference')
        self.facet_sensor = facet_sensor
        self.eye_origin = eye_origin
        self._eye_offsets = None
        if eye_origin == 'eye_mass':
            # Local offsets only. The principal axes of inertia are not eye axes.
            self._eye_offsets = tuple(cockpit.model.body(name).ipos.copy()
                                      for name in ('LEye','REye'))
        contact_force = getattr(cockpit, "pitch_contact_force_sensing", False)
        if contact_force and not callable(getattr(pilot, "advance", None)):
            raise TypeError("pitch contact force sensing requires a pilot with a per-tick advance method")
        needs_tick = getattr(pilot, "requires_tick_observation", False) or contact_force
        self._advance_held = None if needs_tick else getattr(pilot, "advance_held", None)
        self.target_xy = tuple(target_xy)
        self.neural_ticks = round(plant.dt / DT_S)
        self.eye_ticks = round(.020 / DT_S)
        if not math.isclose(self.neural_ticks * DT_S, plant.dt) or self.neural_ticks < 1:
            raise ValueError("vehicle step must contain a whole positive number of neural ticks")
        if self.eye_ticks % self.neural_ticks:
            raise ValueError("every optical exposure must span whole vehicle steps")
        body = cockpit.observe()
        craft = plant.state()
        if body.tick != 0 or craft.tick != 0:
            raise ValueError("create a fresh loop before restoring a saved episode")
        center = np.mean([body.left_eye.position_mm, body.right_eye.position_mm], axis=0)
        transform = rotation(craft.quaternion)
        # Keep the original panel mount fixed when the sensor moves.
        self._grating = None
        if attitude_grating is None:
            self.optics = CockpitOptics(center, side_attitude_panel=side_attitude_panel,
                                      spectral_spot=spectral_spot, front_altimeter=front_altimeter,
                                      altimeter_dither=altimeter_dither, wide_altimeter=wide_altimeter,
                                      altimeter_tape=altimeter_tape, indexed_altimeter=indexed_altimeter,
                                      altimeter_start_s=altimeter_start_s)
        else:
            if (side_attitude_panel is not False or spectral_spot is not None
                    or altimeter_dither is not False or altimeter_tape is not False):
                raise ValueError("the grating cannot share the side panel, spectral spot, or moving tape")
            self._grating = GratingAttitudeOptics(center, body.right_eye.position_mm,
                                                 GratingDisplay(attitude_grating), placement="front_oblique",
                                                 front_altimeter=front_altimeter, wide_altimeter=wide_altimeter,
                                                 indexed_altimeter=indexed_altimeter, altimeter_start_s=altimeter_start_s)
            self.optics = self._grating
            self._advance_grating(body.tick, transform)
        if spectral_spot is not None and any(tick % self.eye_ticks for tick in spectral_spot.pulse_ticks):
            raise ValueError("spectral pulse edges must align with the optical exposure clock")
        gravity = transform.T @ [0, 0, -GRAVITY * 1000]
        self.gravity = tuple(float(g) for g in gravity)
        self.eyes = self._render_eye_frame(craft, body)
        self._valid = True

    def _advance_grating(self, body_tick, transform):
        # Sample only the physical instrument. The pilot still receives pixels.
        pitch = math.atan2(transform[0, 2], transform[2, 2])
        self._grating.display.advance(body_tick * (DT_S * 1000), pitch, enabled=True)

    def camera_poses(self, body):
        eyes = body.left_eye, body.right_eye
        if self._eye_offsets is None:
            return eyes
        return tuple(replace(eye, position_mm=tuple(np.asarray(eye.position_mm) +
                                                   np.asarray(eye.rotation) @ offset))
                     for eye,offset in zip(eyes,self._eye_offsets,strict=True))

    def _render_eye_frame(self, craft, body):
        transform = rotation(craft.quaternion)
        images, spectral = [], []
        for eye in self.camera_poses(body):
            rgb = self.optics.frame(craft=craft, craft_rotation=transform,
                                    target_xy=self.target_xy, eye_origin_mm=eye.position_mm,
                                    eye_rotation=eye.rotation)
            rgb.setflags(write=False)
            images.append(rgb)
            spectral.append(self.optics.spectral_frame(tick=body.tick, eye_origin_mm=eye.position_mm,
                                                        eye_rotation=eye.rotation))
        if self.facet_sensor is None:
            return EyeFrame(body.tick, *images, *spectral)
        if getattr(self.facet_sensor,'emits_photons',False):
            packet=self.facet_sensor.expose(self.optics,self.camera_poses(body),craft,transform,
                self.target_xy,self.neural_start_tick+body.tick,self.eye_ticks)
            return EyeFrame(body.tick,*images,*spectral,None,self.facet_sensor.identity,packet)
        rgb=self.facet_sensor.capture(self.optics, self.camera_poses(body),craft,transform,self.target_xy)
        return EyeFrame(body.tick, *images, *spectral, rgb, self.facet_sensor.identity)

    def advance(self, *, induction=False, temperature_c=25.0, capture=None, observe_body_step=None,
                external_pitch_torque_nm=0.):
        if not self._valid:
            raise RuntimeError("restore an episode snapshot before continuing a failed step")
        if type(induction) is not bool or not math.isfinite(temperature_c):
            raise ValueError("invalid induction or external temperature")
        craft, body = self.plant.state(), self.cockpit.observe()
        if craft.tick * self.neural_ticks != body.tick:
            raise RuntimeError("vehicle/cockpit clocks have diverged")
        self._valid = False
        if body.tick % self.eye_ticks == 0:
            self.eyes = self._render_eye_frame(craft, body)
            if capture is not None:
                capture(self.plant, self.cockpit, self.eyes)
        controls = body.controls
        applied = (controls.throttle, controls.pitch, controls.yaw, controls.roll)
        held_commands = None
        if self._advance_held is not None:
            commands = self._advance_held(self.neural_start_tick + body.tick,
                                          self.eyes, temperature_c, self.neural_ticks,
                                          induction=induction)
            if len(commands) != self.neural_ticks:
                raise RuntimeError("pilot returned the wrong number of motor commands")
            held_commands = iter(commands)
        for _ in range(self.neural_ticks):
            if held_commands is None:
                observation = Observation(self.eyes, body.left_knee_rad, body.neck_rad, temperature_c,
                                          right_knee_rad=body.right_knee_rad,
                                          right_knee_opening_rad=body.right_knee_opening_rad,
                                          left_knee_opening_rad=getattr(body, "left_knee_opening_rad", None),
                                          pitch_contact_normal_force_model_units=getattr(
                                              body, "pitch_contact_normal_force_model_units", None))
                motors = self.pilot.advance(self.neural_start_tick + body.tick, observation, induction=induction)
            else:
                motors = next(held_commands)
            body = self.cockpit.step(motors, effective_gravity_mm_s2=self.gravity)
            if observe_body_step is not None:
                observe_body_step(body)
        if external_pitch_torque_nm:
            advanced = self.plant.step(*applied, external_pitch_torque_nm=external_pitch_torque_nm)
        else:
            advanced = self.plant.step(*applied)
        transform = rotation(advanced.quaternion)
        if self._grating is not None:
            self._advance_grating(body.tick, transform)
        dv = np.asarray(advanced.velocity) - craft.velocity
        gravity = transform.T @ (np.array([0., 0., -GRAVITY]) - dv / self.plant.dt)
        self.gravity = tuple(float(g) * 1000 for g in gravity)
        self._valid = True
        return advanced, body

    def checkpoint(self):
        if not self._valid:
            raise RuntimeError("failed steps cannot be saved")
        return FlightSnapshot(self.target_xy, self.plant.snapshot(), self.cockpit.snapshot(),
                              self.pilot.checkpoint(), self.eyes, self.gravity, self.neural_start_tick,
                              self.optics.side_attitude_panel, self.optics.spectral_spot,
                              self._grating.checkpoint() if self._grating is not None else None,
                              getattr(self.optics, "front_altimeter", False),
                              getattr(self.optics, "altimeter_dither", False),
                              getattr(self.optics, "wide_altimeter", False),
                              getattr(self.optics, "altimeter_tape", False),
                              getattr(self.optics, "indexed_altimeter", False),
                              getattr(self.optics, "altimeter_start_s", 0.), self.eye_origin)

    def restore(self, state):
        if (state.target_xy != self.target_xy or state.neural_start_tick != self.neural_start_tick or
                state.plant["tick"] * self.neural_ticks != state.body.tick):
            raise ValueError("checkpoint belongs to a different mission or has misaligned clocks")
        if getattr(state, 'eye_origin', 'body') != self.eye_origin:
            raise ValueError('checkpoint has a different eye origin')
        if getattr(state.eyes,'facet_id',None) != getattr(self.facet_sensor,'identity',None):
            raise ValueError('checkpoint has a different facet sensor')
        if state.side_attitude_panel != self.optics.side_attitude_panel:
            raise ValueError("checkpoint has a different attitude instrument layout")
        if state.spectral_spot != self.optics.spectral_spot:
            raise ValueError("checkpoint has a different spectral emitter")
        if getattr(state, "front_altimeter", False) != getattr(self.optics, "front_altimeter", False):
            raise ValueError("checkpoint has a different altimeter layout")
        if getattr(state, "altimeter_dither", False) != getattr(self.optics, "altimeter_dither", False):
            raise ValueError("checkpoint has a different altimeter display mode")
        if getattr(state, "wide_altimeter", False) != getattr(self.optics, "wide_altimeter", False):
            raise ValueError("checkpoint has a different altimeter scale")
        if getattr(state, "altimeter_tape", False) != getattr(self.optics, "altimeter_tape", False):
            raise ValueError("checkpoint has a different altimeter tape")
        if getattr(state, "indexed_altimeter", False) != getattr(self.optics, "indexed_altimeter", False):
            raise ValueError("checkpoint has different altimeter reference marks")
        if getattr(state, "altimeter_start_s", 0.) != getattr(self.optics, "altimeter_start_s", 0.):
            raise ValueError("checkpoint has a different altimeter start cue")
        grating = getattr(state, "attitude_grating", None)
        if self._grating is not None:
            self._grating.validate(grating, state.body.tick * (DT_S * 1000))
        elif grating is not None:
            raise ValueError("checkpoint requires a grating instrument")
        if not 0 <= state.body.tick - state.eyes.tick <= self.eye_ticks:
            raise ValueError("checkpoint has the wrong optical exposure")
        self._valid = False
        self.plant.restore(state.plant)
        self.cockpit.restore(state.body)
        self.pilot.restore(state.pilot)
        if self._grating is not None:
            self._grating.display.restore(grating.state)
        self.eyes, self.gravity = state.eyes, state.effective_gravity_mm_s2
        self._valid = True
