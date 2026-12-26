"""Follow a physical instrument mark through LPT60 and the right motor circuit."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .altimeter_motion_input import indexed_altimeter_drive
from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_reinforcement import AristaTonicProbe, VP2
from .grating_attitude import GratingProgram
from .live_optical_relay_check import one_arm, first_delta
from .loaded_pitch_visual_check import record
from .local_mark_motion import LocalMarkMotion, indexed_mark_error_pixels
from .mission import Mission, TARGETS
from .optics import landing_pad_image_centroid
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY, RocketPlant
from .pitch_synaptic_memory import PitchPlasticRoute, PitchSynapticMemory
from .resident_cpg_context_check import TILT, apply_candidate, load_candidate
from .resident_pilot import MOTOR_BODIES, THROTTLE_EXTENSOR_BODY, RightKneeInput, compact_indices
from .resident_proprio_throttle_check import (
    GAIN_MV_PER_RAD, PERTURBATION_RAD, SOURCES as LEFT_KNEE_AFFERENTS, perturbed_body,
)
from .resident_signed_flexion_readiness import ObservedMotorCircuit, SELECTED
from .resident_visual_motion import ResidentVisualMotionPilot
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


PAIRS = ((11043, 59341, 80), (10583, 59289, 58))
DN = 10045
BODY_ORDER = (*SELECTED[:-2], *(row[0] for row in PAIRS))
FLEXOR_PREMOTOR_ORDER = (*BODY_ORDER[:14], 11711, 10124, 800375, 800371, *BODY_ORDER[18:])
GAMMA_OUTPUTS = (10704, 11402)
GAMMA_PULSE_TICKS = frozenset(range(999, 2000, 100))
MEMORY_TEST_PULSES = frozenset((710, 1405, 2092, 2776))


class ActionReinforcer:
    """Emit a pulse on additional corrective travel of the actual lever."""

    travel = .004

    def __init__(self, owner, steps, tilt_deg):
        self.owner = owner
        self.stop_tick = steps * 50
        self.side = np.sign(tilt_deg)
        self.next_level = None

    def __call__(self, observation):
        _, lever, pitch, velocity = observation
        corrective_travel = -self.side * lever
        if self.next_level is None:
            self.next_level = corrective_travel + self.travel
        elif (self.side * pitch > 0. and self.side * velocity < 0. and corrective_travel >= self.next_level
              and self.owner.tick < self.stop_tick):
            self.owner.memory_pulses.add(self.owner.tick)
            self.next_level = corrective_travel + self.travel


class MarkEye(StreamingVS):
    def __init__(self, rays, population, replay, *, indexed=False, rate=False, rate_cut=False,
                 indexed_height=False):
        super().__init__(rays, population)
        self.detector = LocalMarkMotion(85)
        self.replay = replay
        self.indexed = indexed
        self.rate = rate
        self.rate_cut = rate_cut
        self.frames, self.samples = [], []
        self.held = (0., 0.)
        self.indexed_height = indexed_height
        self.height_held = self._next_height = 0.

    def advance(self, start_ms, right_rgb, hold_ms=1):
        if self.replay is not None:
            right_rgb = self.replay[start_ms // 20]
        if start_ms % 20 == 0:
            self.frames.append(right_rgb.copy())
            if self.indexed_height:
                self.height_held = self._next_height
                self._next_height = indexed_altimeter_drive(right_rgb)
            if self.indexed:
                error = None if self.rate_cut else indexed_mark_error_pixels(right_rgb, rate=self.rate)
                if error is None:
                    self.held = (0., 0.)
                else:
                    strength = self.detector.MAX_EQUILIBRIUM_MV
                    self.held = tuple(strength * np.clip((sign * error - 1.) / 2., 0., 1.)
                                      for sign in (1, -1))
            else:
                self.held = self.detector.observe(right_rgb)
        self.samples.append(self.held)
        return super().advance(start_ms, right_rgb, hold_ms)


class MarkCircuit(ObservedMotorCircuit):
    def __init__(self, ctx, boundary, library, *, flexor_sources=(10583,), flexor_background_mv=0.,
                 height_increment_mv=0., left_dng100_background_mv=0., cuda_toolkit_bin=None):
        if not np.isfinite(height_increment_mv) or height_increment_mv < 0.:
            raise ValueError("Height input must be finite and nonnegative")
        if height_increment_mv and 10583 in flexor_sources:
            raise ValueError("Height input requires a separate LPT60 from the pitch inputs")
        if (not np.isfinite(left_dng100_background_mv) or left_dng100_background_mv < 0.
                or (left_dng100_background_mv and not height_increment_mv)):
            raise ValueError("Left DNg100 background requires a finite nonnegative value and height input")
        super().__init__(ctx, boundary, apl_native_library=library, cuda_toolkit_bin=cuda_toolkit_bin)
        self.relays = compact_indices(ctx["ids"], (11043, *flexor_sources))
        self.height_relay = compact_indices(ctx["ids"], (10583,))[0] if height_increment_mv else None
        self.height_increment_mv = height_increment_mv
        self.left_input_columns = (list(compact_indices(ctx["ids"], (10056, *LEFT_KNEE_AFFERENTS)))
                                   if height_increment_mv else [])
        if set(self.left_input_columns).intersection(self.relays):
            raise ValueError("Left throttle and pitch inputs must use independent columns")
        self.left_background = (1. - float(self.reference.a)) * left_dng100_background_mv
        self.left_knee_drive_mv = 0.
        self.increment = (1. - self.reference.a) / self.reference.a
        self.flexor, = compact_indices(ctx["ids"], (810098,))
        self.flexor_background = self.increment * flexor_background_mv
        self.gamma_outputs = compact_indices(ctx["ids"], GAMMA_OUTPUTS)
        self.gamma_probe = False
        self.plastic_route = None
        self.memory_test_induction = False
        self.center_pitch_eligibility = False
        self.memory_pulses = set()
        self.eye = None

    def enable_pitch_memory(self, source, target, base_weight):
        if self.tick != 0 or self.plastic_route is not None:
            raise ValueError("pitch memory must be enabled once at construction")
        cutover = self.reference.cutover
        self.plastic_route = PitchPlasticRoute(cutover.route, source, target, base_weight)
        if self._cuda is None:
            cutover.route = self.plastic_route

    def _pitch_arrival(self):
        route = self.plastic_route
        if route is None:
            return None
        return route.source, route.target, route.base_weight * route.state.change

    def checkpoint(self):
        circuit = super().checkpoint()
        return circuit if self.plastic_route is None else (circuit, self.plastic_route.state)

    def restore(self, snapshot):
        if self.plastic_route is None:
            super().restore(snapshot)
        else:
            circuit, state = snapshot
            super().restore(circuit)
            self.plastic_route.restore(state, self.tick)

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if point_inputs[:, self.relays].any():
            raise ValueError("LPT60 inputs must come from the held image")
        if self.flexor_background and point_inputs[:, self.flexor].any():
            raise ValueError("The fixed flexor background needs an independent input column")
        height_drive = 0.
        if self.height_relay is not None:
            if not self.eye.indexed_height or point_inputs[:, self.height_relay].any():
                raise ValueError("Height input requires the held image and an independent column")
            if point_inputs[:, self.left_input_columns].any():
                raise ValueError("Left throttle requires independent background and afferent columns")
            if not np.isfinite(self.left_knee_drive_mv) or self.left_knee_drive_mv < 0.:
                raise ValueError("Left knee input must be finite and nonnegative")
            height_drive = self.height_increment_mv * self.eye.height_held
        extension, flexion = self.eye.held
        point_inputs[:, self.relays[0]] = self.increment * extension
        point_inputs[:, self.relays[1:]] = self.increment * flexion
        if self.flexor_background:
            point_inputs[:, self.flexor] = self.flexor_background
        pulse = self.gamma_probe and start_tick in GAMMA_PULSE_TICKS
        try:
            if self.height_relay is not None:
                point_inputs[:, self.height_relay] = height_drive
                point_inputs[:, self.left_input_columns[0]] = self.left_background
                point_inputs[:, self.left_input_columns[1:]] = self.left_knee_drive_mv
            if pulse:
                if point_inputs[:, self.gamma_outputs].any():
                    raise ValueError("The gamma output probe requires independent input columns")
                point_inputs[:, self.gamma_outputs] = 8.
            result = super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
            if self.plastic_route is not None:
                pre = observe_nodes.index(self.plastic_route.source)
                post = observe_nodes.index(self.plastic_route.target)
                events = result["spikes"][0]
                self.plastic_route.state = self.plastic_route.state.advance(
                    start_tick, pre=bool(events[pre]), post=bool(events[post]),
                    reinforcement=float(start_tick in self.memory_pulses), induction=self.memory_test_induction,
                    center_eligibility=self.center_pitch_eligibility)
            return result
        finally:
            if self.height_relay is not None:
                point_inputs[:, self.height_relay] = 0.
                point_inputs[:, self.left_input_columns] = 0.
            if pulse:
                point_inputs[:, self.gamma_outputs] = 0.
            point_inputs[:, self.relays] = 0.
            if self.flexor_background:
                point_inputs[:, self.flexor] = 0.


class JointMarkPilot(ResidentVisualMotionPilot):
    """Run both passive controls from a common live eye and separate knee observations."""

    def __init__(self, circuit, ids, eye, right_knee, left_knee_reference_rad, *, monitor_bodies=()):
        if (not eye.indexed or not eye.indexed_height or eye.replay is not None
                or circuit.height_relay is None or right_knee is None
                or not np.isfinite(left_knee_reference_rad)):
            raise ValueError("joint flight requires live indexed instruments and both knees")
        super().__init__(circuit, ids, NoDirectPointDrive(), eye, coupling_enabled=False, right_knee=right_knee,
                         left_throttle=True, monitor_bodies=monitor_bodies)
        self.left_knee_reference_rad = float(left_knee_reference_rad)
        circuit.eye = eye
        circuit.observation_count = len(self.observe)
        motor_ids = (*MOTOR_BODIES, THROTTLE_EXTENSOR_BODY)
        self.motor_columns = [self.observe.index(index) for index in compact_indices(ids, motor_ids)]
        self.step_motor_counts = np.zeros(len(self.motor_columns), dtype=np.int64)

    def advance(self, tick, observation, *, induction):
        opening = observation.left_knee_rad
        if not np.isfinite(opening):
            raise ValueError("left knee input requires a finite physical angle")
        self.circuit.left_knee_drive_mv = GAIN_MV_PER_RAD * max(0., opening - self.left_knee_reference_rad)
        try:
            command = super().advance(tick, observation, induction=induction)
            self.step_motor_counts += self.last_trace["spikes"][0, self.motor_columns]
            return command
        finally:
            self.circuit.left_knee_drive_mv = 0.

    def checkpoint(self):
        eye = self.detector
        profile = (self.left_knee_reference_rad, self.circuit.height_increment_mv, eye.rate, eye.rate_cut)
        return super().checkpoint(), profile, eye.held, eye.height_held, eye._next_height

    def restore(self, state):
        snapshot, profile, pitch, height, pending = state
        eye = self.detector
        if (profile != (self.left_knee_reference_rad, self.circuit.height_increment_mv, eye.rate, eye.rate_cut)
                or len(pitch) != 2 or not all(0. <= value <= 1. for value in (height, pending))
                or not all(0. <= value <= eye.detector.MAX_EQUILIBRIUM_MV for value in pitch)):
            raise ValueError("joint flight checkpoint has incompatible sensory state")
        super().restore(snapshot)
        eye.held, eye.height_held, eye._next_height = pitch, height, pending


def episode(bench, body, pilot, polarity, *, indexed=False, rate=False):
    return EmbodiedFlight(bench, body, pilot, (5., 3.),
                          attitude_grating=GratingProgram(0., polarity, local_mark=True, indexed_mark=indexed,
                                                          rate_mark=rate))


def continuous_recall(flight, origin_body, start_pitch, delay_steps, probe_steps, arm, output,
                      recorder_factory=None):
    owner, body, pilot = flight.pilot.circuit, flight.cockpit, flight.pilot
    eye = owner.eye
    trained = owner.plastic_route.state
    pulses = sorted(owner.memory_pulses)
    owner.memory_test_induction = False
    owner.memory_pulses.clear()
    owner.record_prepared = False
    owner.prepared.clear()
    for step in range(delay_steps):
        flight.advance(induction=False)
        pilot.rows.clear()
        eye.frames.clear()
        eye.samples.clear()
        if (step + 1) % 200 == 0:
            print(f"{arm}: delay tick {owner.tick - trained.tick}", flush=True)
    retained = owner.plastic_route.state
    if retained.tick - trained.tick != delay_steps * flight.neural_ticks:
        raise ValueError("continuous delay lost neural ticks")
    body.restore(origin_body)
    pilot.activation = (0., 0.)
    recall = EmbodiedFlight(PitchBench(start_pitch), body, pilot, flight.target_xy,
                             neural_start_tick=retained.tick,
                             attitude_grating=GratingProgram(0., 1, local_mark=True, indexed_mark=True))
    recorder = recorder_factory(recall) if recorder_factory is not None else None
    probe = record(recall, probe_steps, capture=recorder.capture if recorder is not None else None)
    if owner.memory_test_induction or owner.memory_pulses:
        raise RuntimeError("recall re-enabled pitch induction or reinforcement")
    if owner.plastic_route.state.tick != retained.tick + probe_steps * recall.neural_ticks:
        raise RuntimeError("recall lost neural ticks")
    np.savez_compressed(output / f"{arm}_recall.npz", **probe)
    if recorder is not None:
        recorder.close()
    owner.record_prepared = True
    return {"delay_start_tick": trained.tick, "recall_start_tick": retained.tick,
            "recall_final_tick": owner.plastic_route.state.tick,
            "recall_final_gain": owner.plastic_route.state.gain,
            "trained_gain": trained.gain, "retained_gain": retained.gain,
            "training_state": vars(trained), "training_reinforcement_ticks": pulses,
            "mean_abs_pitch_deg": float(np.degrees(np.abs(probe["bench"][:, 2])).mean()),
            "final_pitch_deg": float(np.degrees(probe["bench"][-1, 2]))}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    rays, population, _ = accepted_population(args.visual_worker, args.visual_parent)
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, args.tilt_deg,
                                      spring_reference_rad=0. if args.unloaded_pitch_lever else None,
                                      stick_gap_mm=args.stick_gap_mm,
                                      pitch_fork_offset_mm=args.pitch_fork_offset_mm)
    origin = body.snapshot()
    neutral = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    knee = RightKneeInput(neutral.observe().right_knee_opening_rad, 2.)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    candidate = load_candidate()
    if candidate["graph_id"] != GRAPH_ID:
        raise ValueError("Wrong graph for the right CPG profile")
    cpg_edges = apply_candidate(ctx, candidate)
    if args.extensor_edge_gain != 1.:
        if (10045, 815678, 4, 24666786) not in map(tuple, cpg_edges):
            raise ValueError("Missing pinned DNg100 to extensor pair")
        ctx["weight"][24666786] *= args.extensor_edge_gain
    ids = ctx["ids"]
    def check_pair(source, target, edge, count):
        dn, = compact_indices(ids, (target,))
        pre, = compact_indices(ids, (source,))
        if (not ctx["row"][dn] <= edge < ctx["row"][dn + 1] or ctx["col"][edge] != pre
                or ctx["counts"][edge] != count or ctx["weight"][edge] != .02 * count
                or edge in ctx["pairs"]["edge_ids"]):
            raise ValueError("Wrong ordinary LPT60 pair")
    for source, edge, count in PAIRS:
        check_pair(source, DN, edge, count)

    args.output.mkdir(parents=True, exist_ok=True)
    body_order = FLEXOR_PREMOTOR_ORDER if args.observe_flexor_premotor else BODY_ORDER
    flexor_sources = (10583,)
    intervention = tuple((src, DN, edge, count) for src, edge, count in PAIRS)
    engineered = ()
    if args.indexed_flexor:
        selection = json.loads(args.indexed_flexor.read_bytes())
        route = selection["results"]["810098"]["two_pairs"][0]
        if (selection["graph_sha256"] != GRAPH_ID or route["visual_type"] != "LLPC1"
                or route["side"] != "R" or route["relay"] != 13805 or route["visual_contacts"] != 453
                or len(route["visual_edges"]) != 54):
            raise ValueError("Unexpected LLPC1 projection")
        input_pairs = tuple((src, 13805, edge, count) for src, count, edge in route["visual_edges"])
        engineered = (*input_pairs, (13805, 810098, 24258758, 21))
        for source, target, edge, count in engineered:
            check_pair(source, target, edge, count)
            ctx["weight"][edge] = .275 * count
        flexor_sources = tuple(pair[0] for pair in input_pairs)
        intervention = ((11043, DN, 59341, 80), *input_pairs)
        body_order = (*body_order[:-2], 11043, input_pairs[0][0])

    if args.lpt60_gain != 1.:
        ctx["weight"][59341] *= args.lpt60_gain

    if args.joint_ground:
        apply_candidate(ctx, candidate, side="left")
        body, left_reference = perturbed_body(
            args.body, args.asset_manifest, throttle_contact=True, left_knee_return_offset_rad=PERTURBATION_RAD,
            throttle_return_stiffness=.25, right_pitch_controls=True, stick_gap_mm=args.stick_gap_mm,
            pitch_fork_offset_mm=args.pitch_fork_offset_mm)
        owner = MarkCircuit(ctx, args.boundary_dir, args.apl_native_library, flexor_sources=flexor_sources,
                            flexor_background_mv=6., height_increment_mv=.075, left_dng100_background_mv=6.9,
                            cuda_toolkit_bin=args.cuda_toolkit_bin)
        subthreshold_scale = 1. - float(owner.reference.a)
        right_background = 6.9 if args.dng100_background_mv is None else args.dng100_background_mv
        owner.delta_mv = right_background * subthreshold_scale
        if args.extensor_background_mv is not None:
            owner.bias = args.extensor_background_mv * subthreshold_scale
        owner.record_prepared = False
        eye = MarkEye(rays, population, None, indexed=True, indexed_height=True, rate_cut=args.joint_pitch_cut)
        pilot = JointMarkPilot(owner, ids, eye, knee, left_reference, monitor_bodies=(10583, 11043, 10056, 10045))
        flight = EmbodiedFlight(RocketPlant(), body, pilot, TARGETS[args.target or "left"], front_altimeter=True,
                                wide_altimeter=True, indexed_altimeter=True, altimeter_start_s=2.,
                                attitude_grating=GratingProgram(0., 1, local_mark=True, indexed_mark=True,
                                                                pitch_mark_gain=args.pitch_mark_gain))
        recorder = None
        if args.record_arm == "moving":
            from .capture import FlightRecorder
            recorder = FlightRecorder(args.output / "joint_ground_capture", target_xy=flight.target_xy,
                                      optics=flight.optics, label="JOINT SIMULATOR | GROUND START",
                                      ffmpeg=args.ffmpeg)
        capture = recorder.capture if recorder is not None else None
        mission = Mission(flight.plant.state(), flight.target_xy, flight.plant.dt) if args.score_mission else None
        states = []
        pad_samples = []
        motor_counts = np.zeros((args.steps, len(pilot.motor_columns)), dtype=np.int64)
        restore_verified = False
        for step in range(args.steps):
            checkpoint = flight.checkpoint() if step == args.verify_restore_at_step else None
            pilot.step_motor_counts.fill(0)
            # Matched 180 ms disturbance in the plant, outside the pilot.
            gust = args.pitch_gust_nm if 480 <= step < 516 else 0.
            state, _ = flight.advance(capture=capture, external_pitch_torque_nm=gust)
            states.append(state)
            if not pad_samples or pad_samples[-1][0] != flight.eyes.tick:
                pad_samples.append((flight.eyes.tick, landing_pad_image_centroid(flight.eyes.right_rgb)))
            motor_counts[step] = pilot.step_motor_counts
            if checkpoint is not None:
                eye_hash = sha256(flight.eyes.right_rgb.tobytes()).digest()
                physical_after_step = body.snapshot()
                flight.restore(checkpoint)
                pilot.step_motor_counts.fill(0)
                resumed, _ = flight.advance(external_pitch_torque_nm=gust)
                if (resumed != state or body.snapshot() != physical_after_step
                        or sha256(flight.eyes.right_rgb.tobytes()).digest() != eye_hash
                        or not np.array_equal(pilot.step_motor_counts, motor_counts[step])):
                    raise RuntimeError(f"joint flight diverged after restoring vehicle step {step}")
                restore_verified = True
            if mission is not None:
                mission.record(state)
                if mission.complete:
                    break
            if (step + 1) % 100 == 0:
                print(f"Joint flight {state.time:.3f} s, clearance {state.foot_clearance:.6f} m", flush=True)
        motor_counts = motor_counts[:len(states)]
        result = {
            "graph_sha256": GRAPH_ID,
            "scope": "Joint ground-start altitude and pitch input, no induction or reinforcement",
            "backend": "windows_cuda" if args.cuda_toolkit_bin is not None else "cpu",
            "target_xy_m": flight.target_xy,
            "pitch_gust_nm": args.pitch_gust_nm,
            "pitch_gust_steps": [480, 516] if args.pitch_gust_nm else None,
            "pitch_optical_input_cut": args.joint_pitch_cut,
            "pitch_mark_gain": args.pitch_mark_gain,
            "first_clear_s": next((s.time for s in states if s.support_mask == 0 and s.foot_clearance > .01), None),
            "peak_clearance_m": max(s.foot_clearance for s in states),
            "peak_thrust_n": max(s.thrust for s in states),
            "peak_abs_pitch_command": max(abs(s.applied[1]) for s in states),
            "through_cue_peak_thrust_n": max((s.thrust for s in states if s.time <= 2.), default=0.),
            "motor_body_order": (*MOTOR_BODIES, THROTTLE_EXTENSOR_BODY),
            "motor_spike_counts": motor_counts.sum(axis=0).tolist(),
            "right_eye_pad_samples_row_col_pixels": pad_samples,
            "right_dng100_background_equilibrium_mv": right_background,
            "right_extensor_background_equilibrium_mv": owner.bias / subthreshold_scale,
        }
        if mission is not None:
            result["mission_complete"] = mission.complete
            result["mission"] = asdict(mission.result()) if mission.complete else None
        if args.verify_restore_at_step is not None:
            result["verified_restore_step"] = args.verify_restore_at_step if restore_verified else None
        np.savez_compressed(
            args.output / "joint_ground_trace.npz", time_s=[s.time for s in states],
            thrust_n=[s.thrust for s in states], clearance_m=[s.foot_clearance for s in states],
            support_mask=[s.support_mask for s in states], applied=[s.applied for s in states],
            quaternion=[s.quaternion for s in states], angular_velocity=[s.angular_velocity for s in states],
            position_m=[s.position for s in states], velocity_m_s=[s.velocity for s in states],
            motor_spikes_per_step=motor_counts,
            pitch_optical_drive_mv_per_ms=np.asarray(eye.samples, dtype=np.float64).reshape(-1, 2))
        (args.output / "joint_ground.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)
        if recorder is not None:
            print(f"Synchronized views: {recorder.close()}", flush=True)
        owner.close()
        return

    def make_episode(bench, body, pilot, polarity):
        if args.rate_mark_probe:
            bench.velocity = np.radians(rate_by_arm[arm])
        return episode(bench, body, pilot, polarity, indexed=args.indexed_flexor is not None,
                       rate=args.rate_mark_probe)

    traces, tape = {}, None
    thermal = None
    arms = [("moving", 1), ("moving_edge_cut", 1)]
    if not args.edge_cut_only:
        arms.insert(1, ("reversed", -1))
    if args.thermal_probe:
        # Keep the two optical-source columns last for the established readout.
        extra = (10736, 10175, 10273, 86372, 84884, 11327, 11900, *(body for _, body, _ in VP2))
        body_order = (*body_order[:-2], *extra, *body_order[-2:])
        thermal = AristaTonicProbe(ids, allocation="per_arista")
        arms = [("moving", 1), ("warm", 1)]
    if args.gamma_output_probe:
        extra = (*GAMMA_OUTPUTS, 11121, 11423, 10070, 10005, 523987)
        body_order = (*body_order[:-2], *extra, *body_order[-2:])
        arms = [("moving", 1), ("gamma_stimulated", 1)]
    if args.synaptic_memory_probe:
        arms = [("moving", 1), ("memory_induction", 1)]
    if args.contingent_memory_probe:
        arms = [("contingent", 1), ("moving", 1), ("phase_control", 1)]
    rate_by_arm = {"moving": 0., "positive_rate": .35, "negative_rate": -.35}
    if args.rate_mark_probe:
        arms = [(name, 1) for name in rate_by_arm]
    retention = {}
    if args.retained_memory_probe:
        parent_path, expected = args.retained_memory_probe
        raw = Path(parent_path).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("retention parent digest mismatch")
        parent = json.loads(raw)
        if (parent["graph_sha256"] != GRAPH_ID or parent["tilt_deg"] != args.tilt_deg
                or parent["dng100_background_equilibrium_mv"] != args.dng100_background_mv
                or parent["extensor_background_equilibrium_mv"] != args.extensor_background_mv
                or parent.get("plastic_pair", "visual") != args.plastic_pair
                or parent.get("center_pitch_eligibility", False) != args.center_pitch_eligibility
                or parent.get("unloaded_pitch_lever", False) != args.unloaded_pitch_lever
                or parent.get("stick_gap_mm", .01) != args.stick_gap_mm
                or parent.get("pitch_fork_offset_mm", 0.) != args.pitch_fork_offset_mm
                or parent["flexor_background_equilibrium_mv"] != (6. if args.flexor_background else 0.)):
            raise ValueError("retention parent profile mismatch")
        arms = [(name, 1) for name in ("moving", "contingent", "phase_control")]
        for name, _ in arms:
            state = PitchSynapticMemory(**parent["final_synaptic_memory"][name])
            if state.tick != parent["steps"] * 50:
                raise ValueError("retention parent clock mismatch")
            for _ in range(100_000):
                state = state.advance(state.tick)
            retention[name] = state
    if args.record_arm is not None and args.record_arm not in dict(arms):
        raise ValueError("requested recording arm is absent from this probe")
    final_memory = {}
    pulse_history = {}
    continuous = {}
    recall_tilt = args.tilt_deg if args.recall_tilt_deg is None else args.recall_tilt_deg
    for arm_index, (arm, polarity) in enumerate(arms):
        if arm_index == 0 or arm == "moving_edge_cut":
            if arm == "moving_edge_cut":
                owner.close()
                del owner, neural
                for _, _, edge, _ in intervention:
                    ctx["weight"][edge] = 0.
            owner = MarkCircuit(ctx, args.boundary_dir, args.apl_native_library, flexor_sources=flexor_sources,
                                flexor_background_mv=6. if args.flexor_background else 0.,
                                cuda_toolkit_bin=args.cuda_toolkit_bin)
            owner.observation_count = len(body_order)
            if args.dng100_background_mv is not None:
                owner.delta_mv = args.dng100_background_mv * (1. - float(owner.reference.a))
            if args.extensor_background_mv is not None:
                owner.bias = args.extensor_background_mv * (1. - float(owner.reference.a))
            if args.synaptic_memory_probe or args.contingent_memory_probe or retention:
                owner.center_pitch_eligibility = args.center_pitch_eligibility
                if args.plastic_pair == "extensor":
                    owner.enable_pitch_memory(owner.source, owner.motor, float(ctx["weight"][24666786]))
                elif args.plastic_pair == "flexor":
                    source, target = compact_indices(ids, (13805, 810098))
                    owner.enable_pitch_memory(source, target, float(ctx["weight"][24258758]))
                else:
                    owner.enable_pitch_memory(owner.relays[0], owner.source, float(ctx["weight"][59341]))
            neural = owner.checkpoint()
        owner.gamma_probe = arm == "gamma_stimulated"
        owner.memory_test_induction = not retention and arm in ("memory_induction", "contingent", "phase_control")
        owner.memory_pulses = set(MEMORY_TEST_PULSES) if args.synaptic_memory_probe else set()
        after_step = None
        if args.contingent_memory_probe:
            if arm == "contingent":
                after_step = ActionReinforcer(owner, args.steps, args.tilt_deg)
            elif arm == "phase_control":
                duration = args.steps * 50
                if args.within_window_reward_control:
                    # Shift inside each half independently so exposure by half is preserved.
                    window = duration // 2
                    owner.memory_pulses = {
                        (tick // window) * window + (tick % window + window // 2) % window
                        for tick in pulse_history["contingent"]
                    }
                else:
                    owner.memory_pulses = {(tick + duration // 2) % duration for tick in pulse_history["contingent"]}
            else:
                owner.memory_pulses = set(pulse_history["contingent"])
        eye = MarkEye(rays, population, tape if arm in ("moving_edge_cut", "warm", "gamma_stimulated",
                                                      "memory_induction") else None,
                      indexed=args.indexed_flexor is not None, rate=args.rate_mark_probe,
                      rate_cut=args.rate_mark_cut)
        start = (neural[0], PitchSynapticMemory(change=retention[arm].change)) if retention else neural
        delay = None
        recorder_factory = None
        if arm == args.record_arm:
            from .capture import FlightRecorder

            def recorder_factory(flight):
                phase = "reward-free recall" if args.continuous_delay_steps else "live acquisition probe"
                return FlightRecorder(args.output / f"{arm}_capture", target_xy=flight.target_xy,
                                      optics=flight.optics, label=f"DIAGNOSTIC | {arm} | {phase}",
                                      ffmpeg=args.ffmpeg)

        if args.continuous_delay_steps:
            def delay(flight):
                continuous[arm] = continuous_recall(flight, origin, np.radians(recall_tilt),
                                                     args.continuous_delay_steps,
                                                     args.recall_steps if args.recall_steps is not None else 60,
                                                     arm, args.output, recorder_factory)
        trace = one_arm(owner, start, body, origin, knee, ids, eye, polarity, args.steps,
                        body_order=body_order, make_episode=make_episode, tilt_deg=args.tilt_deg,
                        thermal=thermal, temperature_c=30. if arm == "warm" else 25.,
                        after_step=after_step, continue_episode=delay,
                        recorder_factory=None if args.continuous_delay_steps else recorder_factory)
        np.savez_compressed(args.output / f"{arm}.npz", **trace)
        traces[arm] = trace
        if owner.plastic_route is not None:
            if args.continuous_delay_steps:
                final_memory[arm] = continuous[arm]["training_state"]
                pulse_history[arm] = continuous[arm]["training_reinforcement_ticks"]
                # Publish the arm only after both physical traces are saved.
                arm_result = args.output / f"{arm}_recall.json"
                pending = arm_result.with_suffix(".tmp")
                pending.write_text(json.dumps({
                    "arm": arm, "graph_sha256": GRAPH_ID, "plastic_pair": args.plastic_pair,
                    "backend": "windows_cuda" if args.cuda_toolkit_bin is not None else "cpu",
                    "tilt_deg": args.tilt_deg, "training_steps": args.steps,
                    "recall_tilt_deg": recall_tilt,
                    **continuous[arm],
                }, allow_nan=False, indent=2) + "\n", encoding="utf8")
                pending.replace(arm_result)
            else:
                final_memory[arm] = vars(owner.plastic_route.state)
                pulse_history[arm] = sorted(owner.memory_pulses)
        if arm == "moving":
            tape = trace["observed_right_rgb"]
        print(arm, flush=True)
    moving, matched = traces["moving"], traces[arms[-1][0]]
    reverse = traces.get("reversed")
    if not (args.contingent_memory_probe or args.rate_mark_probe or retention) and (
            not np.array_equal(moving["observed_right_rgb"], matched["observed_right_rgb"])
            or not np.array_equal(moving["vision_prepared_equilibrium"], matched["vision_prepared_equilibrium"])
            or (reverse is not None and args.indexed_flexor is None
                and not np.array_equal(moving["observed_right_rgb"][0], reverse["observed_right_rgb"][0]))):
        raise ValueError("Unmatched optical controls")
    if (args.contingent_memory_probe or retention) and any(
        not np.array_equal(moving["observed_right_rgb"][0], trace["observed_right_rgb"][0])
        for trace in traces.values()
    ):
        raise ValueError("Unmatched initial eye exposure")
    index = body_order.index(DN)
    motors = slice(0, len(MOTOR_BODIES))
    data = {
        "scope": "Opt-in engineered local-mark input on the complete MaleCNS, with diagnostic right CPG background.",
        "backend": "windows_cuda" if args.cuda_toolkit_bin is not None else "cpu",
        "graph_sha256": GRAPH_ID, "cut_pairs": intervention if "moving_edge_cut" in traces else (),
        "body_order": body_order, "steps": args.steps,
        "engineered_weight_pairs": engineered, "engineered_weight_per_contact": .275 if engineered else None,
        "flexor_background_equilibrium_mv": 6. if args.flexor_background else 0.,
        "dng100_background_equilibrium_mv": args.dng100_background_mv,
        "extensor_background_equilibrium_mv": args.extensor_background_mv,
        "lpt60_gain": args.lpt60_gain,
        "extensor_edge_gain": args.extensor_edge_gain,
        "plastic_pair": args.plastic_pair,
        "center_pitch_eligibility": args.center_pitch_eligibility,
        "within_window_reward_control": args.within_window_reward_control,
        "thermal_probe": args.thermal_probe,
        "gamma_output_pulse_finish_ticks": sorted(GAMMA_PULSE_TICKS) if args.gamma_output_probe else [],
        "synaptic_memory_test_pulses": sorted(MEMORY_TEST_PULSES) if args.synaptic_memory_probe else [],
        "final_synaptic_memory": final_memory,
        "memory_reinforcement_ticks": pulse_history,
        "retention_parent_sha256": args.retained_memory_probe[1] if retention else None,
        "retention_delay_ticks": 100_000 if retention else None,
        "retention_transferred_gain": {name: state.gain for name, state in retention.items()},
        "continuous_recall": continuous,
        "recall_tilt_deg": recall_tilt if continuous else None,
        "tilt_deg": args.tilt_deg,
        "initial_pitch_rate_deg_s": rate_by_arm if args.rate_mark_probe else {},
        "rate_mark_cut": args.rate_mark_cut,
        "unloaded_pitch_lever": args.unloaded_pitch_lever,
        "stick_gap_mm": args.stick_gap_mm,
        "pitch_fork_offset_mm": args.pitch_fork_offset_mm,
        "relay_spikes": {name: t["spikes"][:, -2:].sum(axis=0).tolist() for name, t in traces.items()},
        "comparisons": {name: {
            "first_dn_voltage_delta_tick": first_delta(moving["prepared_mv"][:, index],
                                                      other["prepared_mv"][:, index], 1e-10),
            "first_dn_event_delta_tick": first_delta(moving["spikes"][:, index], other["spikes"][:, index]),
            "first_motor_delta_tick": first_delta(moving["spikes"][:, motors], other["spikes"][:, motors]),
            "peak_stick_delta": float(np.abs(moving["bench"][:, 1] - other["bench"][:, 1]).max()),
            "final_pitch_delta_rad": float(moving["bench"][-1, 2] - other["bench"][-1, 2]),
        } for name, other in traces.items() if name != "moving"}
    }
    (args.output / "result.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    owner.close()
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--cuda-toolkit-bin", type=Path, help="Windows CUDA toolkit bin for joint flight or the pitch lesson")
    parser.add_argument("--score-mission", action="store_true",
                        help="Apply the existing full mission acceptance criteria to the joint ground run")
    parser.add_argument("--target", choices=tuple(TARGETS),
                        help="Choose which pad is visible and scored in the joint ground run")
    parser.add_argument("--pitch-gust-nm", type=float, default=0.,
                        help="Signed external pitch torque at 2.400–2.580 s in the joint ground probe")
    parser.add_argument("--joint-pitch-cut", action="store_true",
                        help="Keep the pitch display visible while cutting its neural input")
    parser.add_argument("--pitch-mark-gain", type=float, default=.6,
                        help="Instrument mark displacement in degrees per degree of joint-flight pitch")
    parser.add_argument("--verify-restore-at-step", type=int,
                        help="Replay the given zero-based vehicle step from a joint ground checkpoint")
    parser.add_argument("--record-arm", choices=("moving", "contingent", "phase_control"),
                        help="Record four live views of this arm, during recall if enabled")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable for --record-arm")
    parser.add_argument("--edge-cut-only", action="store_true", help="Run the live arm and matched-image cut control")
    parser.add_argument("--tilt-deg", type=int, choices=(-12, 12), default=TILT)
    parser.add_argument("--observe-flexor-premotor", action="store_true")
    parser.add_argument("--indexed-flexor", type=Path, help="Pinned LLPC1 projection report for the dual-branch probe")
    parser.add_argument("--flexor-background", action="store_true", help="Apply the shared +6 mV flexor background")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--joint-ground", action="store_true",
                        help="Connect both indexed instruments to one resident circuit on the rocket plant")
    probes.add_argument("--thermal-probe", action="store_true", help="Compare the same optical scene at 25 and 30 C")
    probes.add_argument("--gamma-output-probe", action="store_true", help="Apply matched diagnostic pulses to the gamma1 outputs")
    probes.add_argument("--synaptic-memory-probe", action="store_true",
                        help="Apply the same diagnostic reinforcement pulses with and without local induction")
    probes.add_argument("--contingent-memory-probe", action="store_true",
                        help="Reward increases in corrective lever travel and compare timing and induction controls")
    probes.add_argument("--rate-mark-probe", action="store_true",
                        help="Compare opposite initial rotation and rest at the same pitch using the optical rate mark")
    parser.add_argument("--rate-mark-cut", action="store_true",
                        help="Keep the rate mark visible and disconnect its input to the brain")
    parser.add_argument("--unloaded-pitch-lever", action="store_true",
                        help="Use the mechanical zero spring reference in the pitch-rate diagnostic")
    parser.add_argument("--stick-gap-mm", type=float, default=.01,
                        help="Mechanical clearance on each face of the pitch lever")
    parser.add_argument("--pitch-fork-offset-mm", type=float, default=0.,
                        help="Move the pitch lever fork along the cabin x axis")
    probes.add_argument("--retained-memory-probe", nargs=2, metavar=("PARENT", "SHA256"),
                        help="Transfer only the passively aged local gain to a common full-graph start")
    parser.add_argument("--dng100-background-mv", type=float,
                        help="Override the fixed DNg100 background with a subthreshold equilibrium increment")
    parser.add_argument("--extensor-background-mv", type=float,
                        help="Override the fixed extensor background with a subthreshold equilibrium increment")
    parser.add_argument("--lpt60-gain", type=float, default=1.,
                        help="Diagnostic multiplier for the existing positive optical projection")
    parser.add_argument("--extensor-edge-gain", type=float, default=1.,
                        help="Diagnostic multiplier for the existing DNg100 to extensor projection")
    parser.add_argument("--plastic-pair", choices=("visual", "extensor", "flexor"), default="visual")
    parser.add_argument("--center-pitch-eligibility", action="store_true",
                        help="Experimentally subtract the causal synaptic eligibility baseline")
    parser.add_argument("--within-window-reward-control", action="store_true",
                        help="Shift control rewards within each training half independently")
    parser.add_argument("--continuous-delay-steps", type=int, default=0,
                        help="Advance the full graph between contingent training and an aligned recall probe")
    parser.add_argument("--recall-steps", type=int,
                        help="Continuous recall duration in 5 ms steps, default 60")
    parser.add_argument("--recall-tilt-deg", type=float,
                        help="Start the continuous recall at a distinct tilt with the training sign")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.cuda_toolkit_bin is not None and not (args.joint_ground or args.contingent_memory_probe):
        parser.error("--cuda-toolkit-bin requires --joint-ground or --contingent-memory-probe")
    if args.score_mission and not args.joint_ground:
        parser.error("--score-mission requires --joint-ground")
    if args.joint_pitch_cut and not args.joint_ground:
        parser.error("--joint-pitch-cut requires --joint-ground")
    if args.target is not None and not args.joint_ground:
        parser.error("--target requires --joint-ground")
    if not np.isfinite(args.pitch_gust_nm) or (args.pitch_gust_nm and (not args.joint_ground or args.steps < 516)):
        parser.error("a pitch gust requires finite torque, --joint-ground and at least 516 steps")
    if args.verify_restore_at_step is not None and (
            not args.joint_ground or not 0 <= args.verify_restore_at_step < args.steps):
        parser.error("--verify-restore-at-step requires a step within the joint ground run")
    if args.joint_ground and args.indexed_flexor is None:
        parser.error("--joint-ground requires the independent --indexed-flexor projection")
    if args.joint_ground and args.record_arm not in (None, "moving"):
        parser.error("--joint-ground supports recording its moving arm only")
    if args.center_pitch_eligibility and not (args.contingent_memory_probe or args.retained_memory_probe):
        parser.error("--center-pitch-eligibility requires a contingent training or retained probe")
    if args.within_window_reward_control and (not args.contingent_memory_probe or args.steps % 4):
        parser.error("--within-window-reward-control requires contingent training and steps divisible by four")
    if args.dng100_background_mv is not None and not 0. <= args.dng100_background_mv < 7.:
        parser.error("--dng100-background-mv must be in [0, 7)")
    if args.extensor_background_mv is not None and not 0. <= args.extensor_background_mv < 7.:
        parser.error("--extensor-background-mv must be in [0, 7)")
    if not 0. <= args.lpt60_gain <= 2. or (args.lpt60_gain != 1. and args.indexed_flexor is None):
        parser.error("--lpt60-gain must be in [0, 2] and requires --indexed-flexor for a nondefault value")
    if not 1. <= args.extensor_edge_gain <= 3.:
        parser.error("--extensor-edge-gain must be in [1, 3]")
    if args.flexor_background and args.indexed_flexor is None:
        parser.error("--flexor-background requires --indexed-flexor")
    if (args.thermal_probe or args.gamma_output_probe or args.synaptic_memory_probe
            or args.contingent_memory_probe or args.retained_memory_probe or args.rate_mark_probe):
        probe_tilt = -12 if args.plastic_pair == "flexor" else 12
        if args.indexed_flexor is None or args.tilt_deg != probe_tilt or args.edge_cut_only:
            parser.error(f"The matched probes require {probe_tilt:+d} degrees and --indexed-flexor")
    if args.plastic_pair == "flexor" and not (args.contingent_memory_probe or args.retained_memory_probe):
        parser.error("The flexor pair requires a contingent training or retained probe")
    if args.gamma_output_probe and args.steps < 45:
        parser.error("--gamma-output-probe requires at least 45 steps")
    if args.unloaded_pitch_lever and not (
            args.rate_mark_probe or args.contingent_memory_probe or args.retained_memory_probe or args.joint_ground):
        parser.error("--unloaded-pitch-lever requires a rate, memory, or joint ground probe")
    if args.rate_mark_cut and not args.rate_mark_probe:
        parser.error("--rate-mark-cut requires --rate-mark-probe")
    if args.stick_gap_mm != .01 and (not args.unloaded_pitch_lever or not 0. < args.stick_gap_mm < .01):
        parser.error("Reduced stick clearance requires --unloaded-pitch-lever and a gap in (0, 0.01) mm")
    if not np.isfinite(args.pitch_fork_offset_mm) or (args.pitch_fork_offset_mm and not args.unloaded_pitch_lever):
        parser.error("A finite fork offset requires --unloaded-pitch-lever")
    if args.continuous_delay_steps and (not args.contingent_memory_probe or not 0 < args.continuous_delay_steps <= 2000
                                       or args.continuous_delay_steps % 4 or args.steps % 4):
        parser.error("Continuous delay requires contingent training and whole optical exposures")
    if args.recall_steps is not None and (not args.continuous_delay_steps or args.recall_steps < 4
                                         or args.recall_steps % 4):
        parser.error("--recall-steps requires continuous delay and whole optical exposures")
    if args.recall_tilt_deg is not None and (
            not args.continuous_delay_steps or not np.isfinite(args.recall_tilt_deg)
            or not 0. < abs(args.recall_tilt_deg) < 180.
            or args.recall_tilt_deg * args.tilt_deg <= 0.
            or args.recall_tilt_deg == args.tilt_deg):
        parser.error("--recall-tilt-deg requires continuous delay and a distinct tilt with the training sign")
    if (args.synaptic_memory_probe or args.contingent_memory_probe or args.retained_memory_probe) and (
            args.steps < 60 or args.lpt60_gain != 1. or args.extensor_edge_gain != 1.):
        parser.error("Memory probes require at least 60 steps and standard edge weights")
    run(args)
