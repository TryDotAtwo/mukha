"""Route physical sensory inputs through MaleCNS and read selected tibia motor spikes."""

from dataclasses import dataclass
import math

import numpy as np

from .cockpit import DT_S, MotorActivation


# MaleCNS T1/ProLN, right front leg, source-annotated tibial antagonists.
EXTENSOR_BODIES = (804257, 815678)
FLEXOR_BODIES = (810098, 821635, 827188, 1050031705)
MOTOR_BODIES = EXTENSOR_BODIES + FLEXOR_BODIES
# MaleCNS left T1/ProLN Ti extensor, used in the archived left-foreleg probe.
THROTTLE_EXTENSOR_BODY = 815344
RIGHT_KNEE_AFFERENT_BODY = 913052  # Right T1/ProLN SNpp51 extension-sensitive claw candidate.
MUSCLE_DECAY = math.exp(-DT_S / .030)
SPIKE_ACTIVATION = .35


def compact_indices(body_ids, bodies):
    """Resolve explicit IDs against the same body-ID column as the resident graph."""
    bodies = tuple(bodies)
    lookup = {}
    wanted = set(bodies)
    if isinstance(body_ids, np.ndarray) and body_ids.ndim == 1 and body_ids.dtype.kind in "iu":
        column = np.asarray(body_ids)
        limits = np.iinfo(column.dtype)
        represented = np.asarray(
            [body for body in wanted if isinstance(body, (int, np.integer)) and limits.min <= int(body) <= limits.max],
            dtype=column.dtype,
        )
        if len(represented) == len(wanted):
            hits = np.flatnonzero(np.isin(column, represented))
            entries = ((int(index), column[index]) for index in hits)
        else:
            entries = enumerate(column)
    else:
        entries = enumerate(body_ids)
    for index, body_id in entries:
        if body_id in wanted:
            if body_id in lookup:
                raise ValueError(f"ambiguous MaleCNS body {body_id}")
            lookup[body_id] = index
    if len(lookup) != len(wanted):
        raise ValueError(f"missing MaleCNS bodies {sorted(wanted - lookup.keys())}")
    return tuple(lookup[body] for body in bodies)


@dataclass(frozen=True, slots=True)
class RightKneeInput:
    """Diagnostic drive at SNpp51, rectified over the physical reference opening."""

    reference_opening_rad: float
    gain_mv_per_rad: float

    def __post_init__(self):
        opening, gain = float(self.reference_opening_rad), float(self.gain_mv_per_rad)
        if not 0. < opening < math.pi or not (gain >= 0. and math.isfinite(gain * math.pi)):
            raise ValueError("right knee input needs an interior reference angle and finite nonnegative gain")
        object.__setattr__(self, "reference_opening_rad", opening)
        object.__setattr__(self, "gain_mv_per_rad", gain)


@dataclass(frozen=True, slots=True)
class PilotSnapshot:
    tick: int
    circuit: object
    activation: tuple[float, float]
    thermal: object
    left_extensor_activation: float | None = None
    right_knee: RightKneeInput | None = None


class ResidentPilot:
    """Batches only inputs held constant over a craft step.

    The candidate actuator transform pools spikes within each anatomical group
    and applies a saturating twitch with a 30-ms decay. No desired attitude,
    craft telemetry or controller command enters this transform.
    """

    def __init__(self, circuit, body_ids, projector, *, thermal=None, monitor_bodies=(), left_throttle=False,
                 right_knee: RightKneeInput | None = None):
        if len(body_ids) != 167216:
            raise ValueError("resident flight requires the full published MaleCNS graph")
        if type(left_throttle) is not bool:
            raise ValueError("left_throttle must be explicitly enabled or disabled")
        if right_knee is not None and not isinstance(right_knee, RightKneeInput):
            raise TypeError("right_knee must be a RightKneeInput configuration")
        readout = MOTOR_BODIES + tuple(monitor_bodies)
        if len(set(readout)) != len(readout):
            raise ValueError("duplicate flight readout")
        if left_throttle and THROTTLE_EXTENSOR_BODY not in readout:
            readout += (THROTTLE_EXTENSOR_BODY,)
        self._left_extensor_column = readout.index(THROTTLE_EXTENSOR_BODY) if left_throttle else None
        # An optical owner consumes rates, never a simultaneous voltage image.
        self._retina = getattr(circuit, "retina", None)
        if self._retina is not None and projector is not None:
            raise ValueError("molecular optics and a point image cannot drive the same eye")
        if self._retina is None and projector is None:
            raise ValueError("provide the circuit retina or a point image projector")
        self.circuit, self.projector, self.thermal = circuit, projector, thermal
        self.activation = (0.0, 0.0)
        self.left_extensor_activation = 0.0 if left_throttle else None
        self.observe = compact_indices(body_ids, readout)
        self._right_knee = right_knee
        self._right_knee_index = (None if right_knee is None
                                  else compact_indices(body_ids, (RIGHT_KNEE_AFFERENT_BODY,))[0])
        self.n = len(body_ids)
        self._cached_eye = None
        self._vision_inputs = None
        self._drive = None
        self.last_trace = None

    @property
    def requires_tick_observation(self):
        return self._right_knee is not None

    def advance(self, tick, observation, *, induction):
        right_knee_drive = 0.
        if self.requires_tick_observation:
            opening = observation.right_knee_opening_rad
            if opening is None or not 0. <= opening <= math.pi:
                raise ValueError("right knee input requires a measured physical opening angle")
            extension = opening - self._right_knee.reference_opening_rad
            right_knee_drive = self._right_knee.gain_mv_per_rad * max(0., extension)
        return self._advance(tick, observation.eyes, observation.temperature_c, 1, induction=induction,
                             right_knee_drive=right_knee_drive)[0]

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        if self.requires_tick_observation:
            raise ValueError("right knee input requires a fresh physical observation every tick")
        return self._advance(tick, eyes, temperature_c, ticks, induction=induction)

    def _advance(self, tick, eyes, temperature_c, ticks, *, induction, right_knee_drive=0.):
        if tick != self.circuit.tick or type(ticks) is not int or not 1 <= ticks <= 4096:
            raise ValueError("invalid resident flight clock")
        if type(induction) is not bool or not math.isfinite(temperature_c):
            raise ValueError("invalid resident flight condition")
        if self.thermal is None and (induction or temperature_c != 25.0):
            raise ValueError("a thermal afferent bridge is required for the flight lesson")
        if eyes.tick > tick:
            raise ValueError("eye exposure is ahead of the resident clock")
        if self._cached_eye is not eyes:
            if self._retina is None:
                self._vision_inputs = self.projector.project(eyes)
            elif getattr(self._retina, 'reads_photons', False):
                self._vision_inputs = self._retina.packet(eyes)
            else:
                self._vision_inputs = self._retina.rates(eyes)
            self._cached_eye = eyes
        channels = {}
        if self._retina is not None:
            if getattr(self._retina, 'reads_photons', False):
                channels['light'] = self._vision_inputs.window(tick,ticks)
            else:
                channels["light"] = np.broadcast_to(self._vision_inputs, (ticks, len(self._vision_inputs)))
        if self._retina is not None and self.thermal is None and self._right_knee is None:
            # One read-only zero row for a whole camera exposure.
            if self._drive is None or len(self._drive) != ticks:
                self._drive = np.broadcast_to(np.zeros(self.n), (ticks, self.n))
        else:
            if self._drive is None or len(self._drive) != ticks:
                self._drive = np.empty((ticks, self.n), dtype=np.float64)
            self._drive.fill(0.0)
            if self._retina is None:
                self._add_drive(self._vision_inputs)
        if self.thermal is not None:
            self._add_drive(self.thermal.project(tick, temperature_c, ticks))
        if right_knee_drive:
            self._drive[0, self._right_knee_index] += right_knee_drive
        result = self.circuit.advance(tick, self._drive, induction=int(induction),
                                      observe_nodes=self.observe, **channels)
        spikes = result["spikes"]
        if (self.circuit.tick != tick + ticks or spikes.dtype != np.uint8 or
                spikes.shape != (ticks, len(self.observe)) or np.any(spikes > 1)):
            raise RuntimeError("resident flight readout has the wrong clock or spike shape")
        self.last_trace = result
        return self._commands(spikes)

    def _commands(self, spikes):
        split = len(EXTENSOR_BODIES)
        extensor, flexor = self.activation
        left = self.left_extensor_activation
        commands = []
        for row in spikes:
            extensor *= MUSCLE_DECAY
            flexor *= MUSCLE_DECAY
            if row[:split].any():
                extensor += (1 - extensor) * SPIKE_ACTIVATION
            if row[split:len(MOTOR_BODIES)].any():
                flexor += (1 - flexor) * SPIKE_ACTIVATION
            if left is not None:
                left *= MUSCLE_DECAY
                if row[self._left_extensor_column]:
                    left += (1 - left) * SPIKE_ACTIVATION
            commands.append(MotorActivation(lf_tibia_extensor=0.0 if left is None else left,
                                            rf_tibia_extensor=extensor, rf_tibia_flexor=flexor))
        self.activation = (extensor, flexor)
        self.left_extensor_activation = left
        return commands

    def _add_drive(self, projection):
        indices, values = (np.asarray(value) for value in projection)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or
                np.any(indices >= self.n) or np.any(indices < 0) or
                np.any(indices[1:] <= indices[:-1]) or values.dtype != np.float64 or
                values.shape not in ((len(indices),), (len(self._drive), len(indices))) or
                not np.isfinite(values).all()):
            raise ValueError("invalid sparse flight sensory input")
        self._drive[:, indices] += values

    def checkpoint(self):
        thermal = None if self.thermal is None else self.thermal.checkpoint()
        return PilotSnapshot(self.circuit.tick, self.circuit.checkpoint(), self.activation, thermal,
                             self.left_extensor_activation, self._right_knee)

    def restore(self, state):
        if (not isinstance(state, PilotSnapshot) or len(state.activation) != 2 or
                not all(0 <= value <= 1 for value in state.activation)):
            raise ValueError("invalid resident pilot checkpoint")
        left = state.left_extensor_activation
        if (left is None) != (self._left_extensor_column is None) or (left is not None and not 0 <= left <= 1):
            raise ValueError("checkpoint has an incompatible left-throttle decoder state")
        if getattr(state, "right_knee", None) != self._right_knee:
            raise ValueError("checkpoint has an incompatible right knee input configuration")
        if self.thermal is None and state.thermal is not None:
            raise ValueError("checkpoint requires the thermal afferent bridge")
        self.circuit.restore(state.circuit)
        if self.circuit.tick != state.tick:
            raise ValueError("resident pilot checkpoint clock disagrees")
        self.activation = state.activation
        self.left_extensor_activation = left
        if self.thermal is not None:
            self.thermal.restore(state.thermal)
        self.last_trace = self._cached_eye = self._vision_inputs = None
