"""Commission the hypothesis-level right tibia actuators on the passive pitch lever."""

import argparse
import json

import mujoco
import numpy as np

from .cockpit import DT_S, Cockpit, MotorActivation


def _opening_deg(data, landmarks):
    femur, knee, tarsus = data.xpos[landmarks]
    proximal, distal = femur - knee, tarsus - knee
    cosine = proximal @ distal / (np.linalg.norm(proximal) * np.linalg.norm(distal))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def check_observation(source, asset_manifest):
    """Perturb only the physical right knee before the ordinary tick-pilot call."""

    from .embodied import EmbodiedFlight
    from .plant import RocketPlant

    class Readout:
        def __init__(self):
            self.observations = []

        def advance(self, tick, observation, *, induction):
            self.observations.append(observation)
            return MotorActivation()

    first = []
    for shift in (False, True):
        body = Cockpit(source, asset_manifest=asset_manifest, right_knee_actuation=True)
        if shift:
            joint = body.model.joint("joint_RFTibia_pitch").id
            qpos = body.model.jnt_qposadr[joint]
            low, high = body.model.jnt_range[joint]
            neutral = body.observe().right_knee_rad
            displaced = neutral + (0.1 if high - neutral > neutral - low else -0.1)
            if not low < displaced < high:
                raise RuntimeError("right-knee readout perturbation would leave joint range")
            body._data.qpos[qpos] = displaced
            mujoco.mj_forward(body.model, body._data)
        pilot = Readout()
        flight = EmbodiedFlight(RocketPlant(), body, pilot, (0., 0.))
        states = [body.observe()]
        flight.advance(observe_body_step=states.append)
        expected = [(state.right_knee_rad, state.left_knee_rad) for state in states[:-1]]
        observed = [(row.right_knee_rad, row.left_knee_rad) for row in pilot.observations]
        if observed != expected:
            raise RuntimeError("pilot knee observation did not use the start-of-tick physical state")
        first.append(pilot.observations[0])

    neutral, shifted = first
    change = shifted.right_knee_rad - neutral.right_knee_rad
    if not np.isclose(abs(change), 0.1, rtol=0., atol=1e-12):
        raise RuntimeError("physical right-knee intervention did not appear at the pilot boundary")
    if ((neutral.left_knee_rad, neutral.neck_rad, neutral.temperature_c, neutral.eyes.tick) !=
            (shifted.left_knee_rad, shifted.neck_rad, shifted.temperature_c, shifted.eyes.tick) or
            not np.array_equal(neutral.eyes.left_rgb, shifted.eyes.left_rgb) or
            not np.array_equal(neutral.eyes.right_rgb, shifted.eyes.right_rgb)):
        raise RuntimeError("right-knee intervention also changed another initial sensory input")
    return {"scope": "physical right foreleg angle at the tick-pilot observation",
            "right_knee_neutral_rad": neutral.right_knee_rad,
            "right_knee_displaced_rad": shifted.right_knee_rad,
            "right_knee_difference_rad": change,
            "matched_body_ticks_per_trial": flight.neural_ticks,
            "other_initial_inputs_equal": True}


def check_resident_afferent(source, asset_manifest):
    """Test actual FlyMimic and the resident input boundary with a recording circuit."""
    from dataclasses import replace
    from types import SimpleNamespace

    from .embodied import EmbodiedFlight
    from .lesson_runtime import physical_start_sha256
    from .plant import RocketPlant
    from .resident_pilot import MOTOR_BODIES, RIGHT_KNEE_AFFERENT_BODY, ResidentPilot, RightKneeInput

    start_tick, source_index, gain = 31, 164222, 2.
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    ids[source_index] = RIGHT_KNEE_AFFERENT_BODY
    projector = SimpleNamespace(project=lambda _: (np.empty(0, dtype=np.int64), np.empty(0)))

    class Recorder:
        def __init__(self):
            self.tick = start_tick
            self.rows = []

        def advance(self, tick, drive, *, induction, observe_nodes):
            if tick != self.tick or induction:
                raise RuntimeError("recording circuit received the wrong clock or mode")
            values = drive[:, source_index]
            if np.count_nonzero(drive) != np.count_nonzero(values):
                raise RuntimeError("right angle reached a node other than the mapped SNpp51")
            self.rows.append((tick, tuple(values)))
            self.tick += len(drive)
            return {"spikes": np.zeros((len(drive), len(observe_nodes)), dtype=np.uint8)}

        def checkpoint(self):
            return self.tick

        def restore(self, tick):
            self.tick = tick
            self.rows.clear()

    body = Cockpit(source, asset_manifest=asset_manifest, right_knee_actuation=True,
                   right_knee_sensing=True, stick_contact=False)
    neutral = body.snapshot()
    reference = body.observe().right_knee_opening_rad
    landmarks = [body.model.body(name).id for name in ("RFFemur", "RFTibia", "RFTarsus1")]
    joint = body.model.joint("joint_RFTibia_pitch").id
    qpos = body.model.jnt_qposadr[joint]
    profile = RightKneeInput(reference, gain)

    def episode(offset, sensor):
        body.restore(neutral)
        body._data.qpos[qpos] += offset
        mujoco.mj_forward(body.model, body._data)
        circuit = Recorder()
        pilot = ResidentPilot(circuit, ids, projector, right_knee=sensor)
        return EmbodiedFlight(RocketPlant(dt=5 * DT_S), body, pilot, (0., 0.), neural_start_tick=start_tick)

    def advance(flight):
        states = [body.observe()]
        opening = states[0].right_knee_opening_rad
        if not np.isclose(opening, np.deg2rad(_opening_deg(body.render_data(), landmarks)), rtol=0, atol=1e-12):
            raise RuntimeError("right knee input disagrees with the interior angle between body landmarks")
        flight.advance(observe_body_step=states.append)
        return np.array([state.right_knee_opening_rad for state in states[:-1]])

    flexed = episode(-.1, profile)
    flexed_angles = advance(flexed)
    if not np.all(flexed_angles < reference) or any(row != (0.,) for _, row in flexed.pilot.circuit.rows):
        raise RuntimeError("flexion produced extension-sensitive afferent input")

    extended = episode(.04, profile)
    extended_angles = advance(extended)
    rows = extended.pilot.circuit.rows
    first_drive = float(rows[0][1][0])
    expected = gain * (extended_angles - reference)
    if (np.ptp(expected) <= 1e-8 or not np.all(expected > 0.) or
            rows != [(start_tick + k, (value,)) for k, value in enumerate(expected)]):
        raise RuntimeError("live pilot did not use the actual opening at each start of tick")
    snapshot = extended.checkpoint()
    wrong = replace(snapshot.pilot, right_knee=RightKneeInput(reference, 2 * gain))
    try:
        extended.pilot.restore(wrong)
    except ValueError as exc:
        if "right knee input" not in str(exc) or extended.pilot.circuit.tick != snapshot.pilot.tick:
            raise
    else:
        raise RuntimeError("pilot restored across different right knee gains")
    if (physical_start_sha256(snapshot) == physical_start_sha256(replace(snapshot, pilot=wrong)) or
            physical_start_sha256(snapshot) != physical_start_sha256(replace(
                snapshot, neural_start_tick=start_tick + 100,
                pilot=replace(snapshot.pilot, tick=snapshot.pilot.tick + 100)))):
        raise RuntimeError("lesson start failed to bind the sensory profile independently of absolute tick")
    extended.pilot.circuit.rows.clear()
    advance(extended)
    continuous_rows = extended.pilot.circuit.rows.copy()
    end = extended.checkpoint()
    extended.restore(snapshot)
    advance(extended)
    if extended.pilot.circuit.rows != continuous_rows or extended.checkpoint().body != end.body:
        raise RuntimeError("restore changed the right angle input or the continued physical state")

    default = episode(.04, None)
    advance(default)
    if default.pilot.circuit.rows != [(start_tick, (0.,) * default.neural_ticks)]:
        raise RuntimeError("the default path stopped batching or acquired right knee drive")
    return {"scope": "physical FlyMimic with recording circuit at the resident input boundary",
            "source_body": RIGHT_KNEE_AFFERENT_BODY, "source_index": source_index,
            "gain_mv_per_rad": gain, "reference_opening_rad": reference,
            "first_flexed_opening_rad": float(flexed_angles[0]),
            "first_extended_opening_rad": float(extended_angles[0]), "first_extended_drive_mv": first_drive,
            "checked_absolute_ticks": [start_tick, start_tick + extended.neural_ticks - 1],
            "restore_exact": True, "default_held": True, "different_gain_rejected": True}


def check_geometry(source, asset_manifest):
    """Probe the loaded cockpit geometry without stepping free joints or muscles."""
    gravity = -1625.0
    body = Cockpit(source, asset_manifest=asset_manifest, right_knee_actuation=True,
                   neck_reference_support=True, rest_gravity_mm_s2=gravity)
    model, data = body.model, body.render_data()
    landmarks = [model.body(name).id for name in ("RFFemur", "RFTibia", "RFTarsus1")]
    joint = model.joint("joint_RFTibia_pitch").id
    address, velocity_address = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    neutral = float(data.qpos[address])
    limited = bool(model.jnt_limited[joint])
    low, high = map(float, model.jnt_range[joint])
    lever_faces = ("foreleg_stick_contact", "foreleg_stick_back_contact")
    pairs = [tuple(model.geom(name).id for name in pair[1:]) for pair in body._pairs
             if pair[0] in lever_faces]
    if len(pairs) != len(lever_faces):
        raise RuntimeError("expected both faces of the existing pitch lever")
    data.qvel.fill(0.)

    def sample(q, speed):
        data.qpos[address], data.qvel[velocity_address] = q, speed
        mujoco.mj_forward(model, data)
        clearances = [float(mujoco.mj_geomDistance(model, data, *pair, 100., None)) for pair in pairs]
        return {"q_rad": float(data.qpos[address]), "qdot_rad_s": float(data.qvel[velocity_address]),
                "opening_deg": _opening_deg(data, landmarks),
                "lever_clearance_mm": dict(zip(lever_faces, clearances))}

    delta = 0.1
    offsets = {}
    for label, displacement in (("minus_0p1", -delta), ("upright", 0.), ("plus_0p1", delta)):
        q = neutral + displacement
        offsets[label] = sample(q, 0.) if displacement == 0. or not limited or low <= q <= high else None

    # If the neutral seed sits near a hard stop, put the matched hold inside
    # the measured range and leave the unreachable requested offset explicit.
    span = min(delta, (high - low) * .45) if limited else delta
    hold = float(np.clip(neutral, low + span, high - span)) if limited else neutral
    if span <= 0.:
        raise RuntimeError("right-knee range cannot support two approach directions")
    paths = {}
    ramp_ticks = 64
    for label, start in (("increasing_q", hold - span), ("decreasing_q", hold + span)):
        speed = (hold - start) / (ramp_ticks * DT_S)
        path = [sample(q, speed) for q in np.linspace(start, hold, ramp_ticks + 1)[:-1]]
        held = sample(hold, 0.)
        paths[label] = {"start": path[0], "last_before_hold": path[-1], "hold": held,
                        "min_approach_clearance_mm": {
                            face: min(row["lever_clearance_mm"][face] for row in (*path, held))
                            for face in lever_faces}}

    increasing = paths["increasing_q"]
    decreasing = paths["decreasing_q"]
    if increasing["hold"] != decreasing["hold"]:
        raise RuntimeError("matched holds differ in knee angle or lever clearance")
    opening_change = decreasing["start"]["opening_deg"] - increasing["start"]["opening_deg"]
    if abs(opening_change) < 0.1:
        raise RuntimeError("joint coordinate does not distinguish physical extension and flexion")
    sampled = [row["lever_clearance_mm"] for row in offsets.values() if row is not None]
    sampled.extend(path["min_approach_clearance_mm"] for path in paths.values())
    minima = {face: min(row[face] for row in sampled) for face in lever_faces}
    return {"scope": "prescribed right-tibia kinematics; static forward geometry of both lever faces",
            "upright_effective_gravity_mm_s2": [0., 0., gravity], "model_identity": body.model_identity,
            "q_limit_rad": [low, high] if limited else None, "offsets_from_upright": offsets,
            "increasing_q_motion": "extension" if opening_change > 0. else "flexion",
            "opening_change_increasing_q_deg": opening_change, "ramp_ticks": ramp_ticks,
            "ramp_dt_s": DT_S, "matched_holds": paths, "minimum_lever_clearance_mm": minima,
            "lever_overlap_in_prescribed_geometry": any(value <= 0. for value in minima.values())}


def _run(source, asset_manifest, gravity, *, require_freefall):
    quiet = MotorActivation()
    commands = {
        "rest": quiet,
        "extensor": MotorActivation(rf_tibia_extensor=1.0),
        "flexor": MotorActivation(rf_tibia_flexor=1.0),
    }
    results = {}
    pitch_traces = {}
    for contact in (True, False):
        body = Cockpit(source, asset_manifest=asset_manifest, right_knee_actuation=True, stick_contact=contact)
        seed = body.snapshot()
        landmarks = [body.model.body(name).id for name in ("RFFemur", "RFTibia", "RFTarsus1")]

        opening_at_rest = _opening_deg(body.render_data(), landmarks)
        for name, activation in commands.items():
            body.restore(seed)
            samples = []
            pair_counts = dict.fromkeys(("foreleg_stick_contact", "foreleg_stick_back_contact"), 0)
            first_contact = None
            for tick in range(1000):
                state = body.step(activation if 200 <= tick < 600 else quiet, gravity)
                if state.controls.yaw or state.controls.roll:
                    raise RuntimeError("one-axis lever left its physical pitch axis")
                opening = _opening_deg(body.render_data(), landmarks)
                samples.append((state.stick_rad[1], state.right_knee_rad, opening - opening_at_rest))
                for pair in state.step_contacts:
                    if pair.name in pair_counts and pair.count:
                        pair_counts[pair.name] += pair.count
                        if first_contact is None:
                            first_contact = tick
            trace = np.asarray(samples)
            key = f"{'engaged' if contact else 'cut'}_{name}"
            pitch_traces[key] = trace[:, 0]
            result = {
                "pitch_rad_min_max": [float(trace[:, 0].min()), float(trace[:, 0].max())],
                "right_knee_rad_min_max": [float(trace[:, 1].min()), float(trace[:, 1].max())],
                "opening_change_deg_min_max": [float(trace[:, 2].min()), float(trace[:, 2].max())],
                "first_stick_contact_transition": first_contact,
                "stick_contact_samples": pair_counts,
            }
            if contact and name != "rest" and require_freefall:
                positive_pitch = name == "flexor"
                face = "foreleg_stick_contact" if positive_pitch else "foreleg_stick_back_contact"
                sign = 1 if positive_pitch else -1
                if (first_contact is None or first_contact < 200 or pair_counts[face] == 0
                        or (sign * trace[:, 0]).max() <= 1e-3 or (sign * trace[:, 0]).min() < -1e-3
                        or (-sign * trace[:, 2]).max() <= 0.05):
                    raise RuntimeError(f"wrong anatomy, contact phase or pitch sign for {name}: {result}")
            elif (not contact or require_freefall) and (first_contact is not None or np.any(trace[:, 0] != 0)):
                raise RuntimeError(f"uncoupled pitch moved with {name} and contact={contact}: {result}")
            results[key] = result
    for name in ("extensor", "flexor"):
        cut = results[f"cut_{name}"]["right_knee_rad_min_max"]
        cut_rest = results["cut_rest"]["right_knee_rad_min_max"]
        if max(abs(a - b) for a, b in zip(cut, cut_rest)) <= 1e-3:
            raise RuntimeError(f"contact cut also suppressed the {name} knee drive")

    idle = pitch_traces["engaged_rest"]
    extensor, flexor = (pitch_traces[f"engaged_{name}"] for name in ("extensor", "flexor"))
    contrasts = {"extensor_min_minus_rest_rad": float((extensor - idle).min()),
                 "flexor_max_minus_rest_rad": float((flexor - idle).max())}
    absolute = extensor.min() < -1e-3 and flexor.max() > 1e-3
    sign_attributable = (contrasts["extensor_min_minus_rest_rad"] < -1e-3
                         and contrasts["flexor_max_minus_rest_rad"] > 1e-3)
    return {"effective_gravity_mm_s2": gravity, "trials": results,
            "absolute_bidirectional_pitch": bool(absolute), "matched_bidirectional_pitch": sign_attributable,
            "quiet_peak_abs_pitch_rad": float(abs(idle).max()), **contrasts}


def check(source, asset_manifest=None, *, lunar_tilt=False):
    result = _run(source, asset_manifest, (0.0, 0.0, 0.0), require_freefall=True)
    loaded = {}
    if lunar_tilt:
        for degrees in (-12, 12):
            theta = np.deg2rad(degrees)
            gravity = (float(1625 * np.sin(theta)), 0.0, float(-1625 * np.cos(theta)))
            loaded[str(degrees)] = _run(source, asset_manifest, gravity, require_freefall=False)
    return {"scope": "imposed motor activation and passive mechanical pitch at the stated effective gravity",
            "pulse_transitions": [200, 600], **result, "lunar_tilt_trials": loaded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--asset-manifest")
    parser.add_argument("--lunar-tilt", action="store_true", help="also record matched ±12° lunar loads")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observation-only", action="store_true", help="check the per-tick pilot readout")
    mode.add_argument("--afferent-only", action="store_true", help="check right opening at the resident input")
    mode.add_argument("--geometry-only", action="store_true", help="map right knee q to interior angle and lever clearance")
    args = parser.parse_args()
    if args.observation_only:
        result = check_observation(args.source, args.asset_manifest)
    elif args.afferent_only:
        result = check_resident_afferent(args.source, args.asset_manifest)
    elif args.geometry_only:
        result = check_geometry(args.source, args.asset_manifest)
    else:
        result = check(args.source, args.asset_manifest, lunar_tilt=args.lunar_tilt)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
