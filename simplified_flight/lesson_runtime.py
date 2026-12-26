"""Advance one scored tilt-lesson stage through the embodied resident loop.

Use a PitchBench-backed EmbodiedFlight with a ResidentPilot. The caller owns
the physical starts, the thermal state and the experiment plan. In particular,
restore the common neural parent for the baseline and training branches, and
keep the live circuit through training, delay and recall. For the optical
pilot, ``retained_probe_snapshot`` combines the planned physical probe with
the retained circuit and detector. Make the fresh flight at the result's
``neural_start_tick`` before restoring it. From one ``flight.checkpoint()``,
use ``physical_start_sha256(snapshot)`` for the planned start and
``lesson_neural_checkpoint_sha256(snapshot.pilot)`` for the neural parent.

One heat phase covers one vehicle step. Its callback receives the absolute
start tick, step length in neural ticks and actual heater command. It returns
the arista temperature held over that step, which is passed to the pilot and
recorded. The delay spans ten seconds at the declared ambient input.
"""

from dataclasses import fields, is_dataclass, replace
import hashlib
import json

import numpy as np

from .learning_gate import (
    DELAY_NS, MODEL_TICK_NS, MOVEMENT_ARMS, MOVEMENT_ONLY, STAGES, StageRecorder,
    _angle, _check_stage_temperature, _error_rad, _knee_opening, _number, _sha_value,
)


def _checkpoint_sha256(snapshot, namespace):
    def describe(value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufc":
                raise ValueError("unsupported checkpoint array dtype")
            array = np.ascontiguousarray(value).reshape(-1)
            contents = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
            return ["array", value.dtype.str, value.shape, contents]
        if type(value) is bytes:
            return ["bytes", len(value), hashlib.sha256(value).hexdigest()]
        if type(value) is dict:
            if any(type(key) not in (int, str) for key in value):
                raise ValueError("unsupported checkpoint key")
            keys = sorted(value, key=lambda key: (type(key).__name__, key))
            return ["dict", [[key, describe(value[key])] for key in keys]]
        if is_dataclass(value) and not isinstance(value, type):
            name = type(value).__module__ + "." + type(value).__qualname__
            return ["record", name, [[field.name, describe(getattr(value, field.name))]
                                      for field in fields(value)]]
        if type(value) is tuple:
            return ["tuple", [describe(item) for item in value]]
        if type(value) is list:
            return ["list", [describe(item) for item in value]]
        if type(value) in (bool, int, float, str) or value is None:
            return value
        raise ValueError("unsupported checkpoint value")

    data = json.dumps(describe(snapshot), separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(namespace + b"\0" + data).hexdigest()


def neural_checkpoint_sha256(snapshot):
    """Hash the circuit, including its absolute clock and learning state."""
    return _checkpoint_sha256(snapshot, b"mukha.tilt-lesson-neural-checkpoint.v1")


def _visual_motion_state(pilot):
    visual = getattr(pilot, "visual_motion", None)
    if visual is not None:
        if (type(pilot.coupling_enabled) is not bool or type(visual.time_ms) is not int or visual.time_ms < 0
                or pilot.tick * MODEL_TICK_NS != visual.time_ms * 1_000_000):
            raise ValueError("invalid visual lesson checkpoint clock or coupling")
    return visual


def lesson_neural_checkpoint_sha256(pilot_snapshot):
    """Bind the circuit and any separately maintained visual history."""
    visual = _visual_motion_state(pilot_snapshot)
    if visual is None:
        return neural_checkpoint_sha256(pilot_snapshot.circuit)
    return _checkpoint_sha256(
        (pilot_snapshot.circuit, visual, pilot_snapshot.coupling_enabled),
        b"mukha.tilt-lesson-neural-checkpoint.visual-motion.v1",
    )


def _native_lesson_state(state, tick):
    from .lamina_ort import OrtCheckpoint
    from .resident_ort_pilot import ResidentOrtSnapshot

    if not isinstance(state, ResidentOrtSnapshot) or state.tick != tick:
        raise ValueError("retained probe requires a native optical checkpoint with aligned clocks")

    def route_identity(route):
        if not isinstance(route, OrtCheckpoint) or route.tick != tick:
            raise ValueError("retained probe requires aligned native optical route clocks")
        return route.config_sha256

    identity = (
        state.profile, state.projector_identity, state.ort_enabled, route_identity(state.ort),
        state.tm2_enabled, state.tm2_release_at_rest,
        None if state.tm2 is None else route_identity(state.tm2),
        state.t5_enabled, None if state.t5 is None else route_identity(state.t5),
        tuple((item.name, item.release_at_rest, route_identity(item.route)) for item in state.candidates),
    )
    return state.point, identity


def retained_probe_snapshot(probe, retained):
    """Rebind the planned physical probe to a retained optical circuit state.

    Both snapshots must use the same stateless thermal peripheral checkpoint.
    A stateful afferent that must continue through recall needs its own protocol.
    """
    origin, current = probe.pilot, retained.pilot
    visuals = (_visual_motion_state(origin), _visual_motion_state(current))
    if type(origin) is not type(current) or (visuals[0] is None) != (visuals[1] is None):
        raise ValueError("retained probe requires the same optical pilot type")
    if visuals[0] is None:
        origin_state, origin_vision = _native_lesson_state(origin.circuit, origin.tick)
        current_state, current_vision = _native_lesson_state(current.circuit, current.tick)
        if origin_vision != current_vision:
            raise ValueError("retained probe requires the same native optical configuration")
        pilot_fields = {}
    else:
        if origin.coupling_enabled is not current.coupling_enabled or visuals[0].identity != visuals[1].identity:
            raise ValueError("retained probe requires the same visual detector and coupling")
        origin_state, current_state = origin.circuit, current.circuit
        pilot_fields = {"visual_motion": visuals[1]}

    def circuit_identity(snapshot, state):
        pilot = snapshot.pilot
        if (type(state) is not dict or state.get("mode") != "combined_cpu_reference"
                or type(state.get("version")) is not int or type(state.get("config_digest")) is not str
                or type(pilot.tick) is not int or pilot.tick < 0
                or type(state.get("point")) is not dict or state["point"].get("tick") != pilot.tick
                or pilot.tick != snapshot.neural_start_tick + snapshot.body.tick):
            raise ValueError("retained probe requires aligned point circuit and flight clocks")
        return state["version"], state["config_digest"]

    if circuit_identity(probe, origin_state) != circuit_identity(retained, current_state) or current.tick < origin.tick:
        raise ValueError("retained probe uses a different circuit configuration or an earlier tick")
    if (origin.right_knee != current.right_knee
            or (origin.left_extensor_activation is None) != (current.left_extensor_activation is None)
            or origin.thermal != current.thermal):
        raise ValueError("retained probe requires the same peripheral configuration and thermal checkpoint")

    pilot = replace(origin, tick=current.tick, circuit=current.circuit, **pilot_fields)
    return replace(probe, pilot=pilot, neural_start_tick=current.tick - probe.body.tick)


def physical_start_sha256(snapshot):
    """Bind a FlightSnapshot's physical start independently of its neural clock."""
    pilot = snapshot.pilot
    physical = {
        "target_xy": snapshot.target_xy,
        "plant": snapshot.plant,
        "cockpit": snapshot.body,
        "eyes": snapshot.eyes,
        "effective_gravity_mm_s2": snapshot.effective_gravity_mm_s2,
        "side_attitude_panel": snapshot.side_attitude_panel,
        "right_motor_activation": pilot.activation,
        "left_extensor_activation": pilot.left_extensor_activation,
        "thermal": pilot.thermal,
    }
    if snapshot.spectral_spot is not None:
        physical["spectral_spot"] = snapshot.spectral_spot
    attitude_grating = getattr(snapshot, "attitude_grating", None)
    if attitude_grating is not None:
        physical["attitude_grating"] = attitude_grating
    for name in ("front_altimeter", "altimeter_dither", "wide_altimeter", "altimeter_tape",
                 "indexed_altimeter", "altimeter_start_s"):
        default = 0. if name == "altimeter_start_s" else False
        value = getattr(snapshot, name, default)
        if value != default:
            physical[name] = value
    right_knee = getattr(pilot, "right_knee", None)
    if right_knee is not None:
        physical["right_knee"] = right_knee
    return _checkpoint_sha256(physical, b"mukha.tilt-lesson-physical-start.v1")


def run_stage(flight, *, stage, arm, ticks, start_sha256, heat_phase,
              temperature_tolerance_c, ambient_c=25.0, target_rad=0.0,
              heat_error_rad=None, donor_heat=None, capture=None, record_training_knee=False):
    """Return one StageRecorder result after advancing the model's own clocks.

    Heat in training follows signed pitch error on the bench or a donor's
    per-tick booleans. Pass the donor schedule unchanged from its training
    stage. The schedule must be constant within each vehicle step. The stage
    labels determine induction and force all other heater commands to False.
    The movement-only control keeps induction enabled during training, with
    heater off and ambient arista input throughout. Set record_training_knee
    for all training arms of a v2 plan to record the opening from before the
    corresponding neural step. Delay and both probes require ambient input.
    If a phase or step fails, no stage is returned. The caller can restore
    its episode from its existing physical and neural checkpoints.
    """
    if stage not in STAGES or arm not in MOVEMENT_ARMS:
        raise ValueError("unknown lesson stage or arm")
    if type(record_training_knee) is not bool:
        raise ValueError("record_training_knee must be a boolean")
    expected_start = _sha_value(start_sha256, "stage start")
    step_ticks = flight.neural_ticks
    if type(ticks) is not int or ticks < 1 or ticks % step_ticks:
        raise ValueError("stage must contain a positive whole number of vehicle steps")
    if stage == "delay" and ticks * MODEL_TICK_NS != DELAY_NS:
        raise ValueError("delay must advance exactly 10 seconds of model time")
    if not callable(heat_phase):
        raise ValueError("stage requires the applied arista temperature phase")
    ambient_c = _number(ambient_c, "ambient temperature")
    tolerance = _number(temperature_tolerance_c, "temperature tolerance")
    if tolerance <= 0:
        raise ValueError("temperature tolerance must be positive")

    training = stage == "training"
    induction = training and arm != "induction_off"
    movement_only = arm == MOVEMENT_ONLY
    track_knee = training and (record_training_knee or movement_only)
    replay_heat = training and arm in ("yoked", "induction_off")
    if donor_heat is not None and not replay_heat:
        raise ValueError("donor waveform is only used for yoked or induction-off training")
    if replay_heat:
        if donor_heat is None or len(donor_heat) != ticks or any(type(on) is not bool for on in donor_heat):
            raise ValueError(f"{arm} training requires one donor heater flag per neural tick")
        if any(donor_heat[offset] != donor_heat[offset - offset % step_ticks] for offset in range(ticks)):
            raise ValueError("donor heater varies within a held vehicle step")
    elif training and not movement_only:
        target_rad = _angle(target_rad, "tilt target")
        heat_error_rad = _angle(heat_error_rad, "heater threshold")
        if not 0 < heat_error_rad < np.pi:
            raise ValueError("heater threshold must be between zero and pi")

    circuit = flight.pilot.circuit
    start_tick = circuit.tick
    craft = flight.plant.state()
    body = flight.cockpit.observe()
    if (start_tick != flight.neural_start_tick + body.tick or
            body.tick != craft.tick * step_ticks):
        raise ValueError("neural, vehicle and cockpit clocks disagree at the stage boundary")
    knee_before = _knee_opening(getattr(body, "right_knee_opening_rad", None)) if track_knee else None
    snapshot = flight.checkpoint()
    actual_start = physical_start_sha256(snapshot)
    if actual_start != expected_start:
        raise ValueError("actual physical and peripheral lesson start differs from the plan")
    visual_motion = getattr(snapshot.pilot, "visual_motion", None) is not None
    recorder = StageRecorder(start_tick, actual_start, lesson_neural_checkpoint_sha256(snapshot.pilot))
    del snapshot
    for offset in range(0, ticks, step_ticks):
        tick = start_tick + offset
        tilt = _angle(flight.plant.pitch_rad, "held bench pitch")
        if not training or movement_only:
            heat_on = False
        elif replay_heat:
            heat_on = donor_heat[offset]
        else:
            heat_on = _error_rad(tilt, target_rad) > heat_error_rad
        temperature = _number(heat_phase(tick, step_ticks, heat_on), "applied arista temperature")
        _check_stage_temperature(temperature, arm=arm, stage=stage, ambient=ambient_c, tolerance=tolerance)

        def observe_body_step(state):
            # The body reports the tick after stepping. The sample names the
            # just-completed neural tick and the inputs held during that tick.
            nonlocal knee_before
            completed = flight.neural_start_tick + state.tick - 1
            recorder.observe(tick=completed, tilt_rad=tilt, heat_on=heat_on,
                             temperature_c=temperature, induction=induction, knee_opening_rad=knee_before)
            if track_knee:
                knee_before = _knee_opening(state.right_knee_opening_rad)

        craft_tick = craft.tick
        craft, body = flight.advance(induction=induction, temperature_c=temperature,
                                     capture=capture, observe_body_step=observe_body_step)
        next_tick = tick + step_ticks
        if (circuit.tick != next_tick or craft.tick != craft_tick + 1 or
                flight.neural_start_tick + body.tick != next_tick or
                len(recorder.samples) != offset + step_ticks):
            raise RuntimeError("lesson step did not advance the expected neural, vehicle and cockpit clocks")

    if visual_motion:
        neural_after = lesson_neural_checkpoint_sha256(flight.pilot.checkpoint())
    else:
        neural_after = neural_checkpoint_sha256(circuit.checkpoint())
    return recorder.finish(runtime_next_tick=circuit.tick, neural_after_sha256=neural_after)
