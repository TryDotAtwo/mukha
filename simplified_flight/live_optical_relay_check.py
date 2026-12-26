"""Measure a native LPT26-to-DNp26 response to physical cockpit frames."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit, MotorActivation
from .loaded_pitch_visual_check import ForceTracePilot, contrast, first_delta, record
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_cpg_context_check import CANDIDATE_SHA, TILT, apply_candidate, load_candidate
from .resident_passive_pitch_check import episode
from .resident_pilot import MOTOR_BODIES, RightKneeInput, compact_indices
from .resident_signed_flexion_readiness import ObservedMotorCircuit, SELECTED
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


RELAY, DESCENDING = 11696, 515575
CSR_EDGE, CONTACTS = 19596721, 185
DURATION_MS, EXPOSURE_MS = 350, 20
VS_EQUILIBRIA_MV = (10.935, 6.081)
ARMS = ("moving", "reversed", "moving_replay", "moving_edge_cut")


class RelayEye(StreamingVS):
    def __init__(self, rays, population, matrices, peaks, *, replay=None):
        super().__init__(rays, population)
        self.direct, self.motion_to_lpi, self.opponent = matrices
        self.peaks = peaks
        self.held = 0.
        self.lpi = np.zeros(len(self.opponent))
        self.samples = []
        self.frames = []
        self.replay = replay

    def observe_relay(self, activity):
        self.lpi = self._a10 * self.lpi + (1. - self._a10) * (self.motion_to_lpi @ activity)
        components = np.asarray([self.direct @ activity, self.opponent @ self.lpi])
        e, i = np.clip(components / self.peaks, 0., 1.)
        self.held = float(VS_EQUILIBRIA_MV[0] * e - VS_EQUILIBRIA_MV[1] * i)
        self.samples.append((*components, self.held))

    def advance(self, start_ms, right_rgb, hold_ms=1):
        if hold_ms != 1:
            raise ValueError("Relay probe needs the resident one-ms observation phase")
        if self.replay is not None:
            right_rgb = self.replay[start_ms // EXPOSURE_MS]
        if start_ms % EXPOSURE_MS == 0:
            self.frames.append(right_rgb.copy())
        elif not np.array_equal(right_rgb, self.frames[-1]):
            raise ValueError("The physical eye exposure changed inside its scheduled interval")
        return super().advance(start_ms, right_rgb, observe_motion=self.observe_relay)


class RelayCircuit(ObservedMotorCircuit):
    def __init__(self, ctx, boundary_dir, *, apl_native_library):
        super().__init__(ctx, boundary_dir, apl_native_library=apl_native_library)
        self.relay, = compact_indices(ctx["ids"], (RELAY,))
        # The point update tests threshold before applying the external
        # increment. This makes the declared constant limit a prepared voltage.
        self.increment = (1. - float(self.reference.a)) / float(self.reference.a)
        self.eye = None

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if self.eye is None or np.any(point_inputs[:, self.relay] != 0.):
            raise ValueError("Candidate relay requires its own causal eye signal")
        point_inputs[:, self.relay] = self.increment * self.eye.held
        try:
            return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        finally:
            point_inputs[:, self.relay] = 0.


def one_arm(owner, origin_cns, body, origin_body, knee, ids, eye, polarity, steps,
            *, body_order=SELECTED, make_episode=episode, tilt_deg=TILT, thermal=None, temperature_c=25.,
            after_step=None, continue_episode=None, recorder_factory=None):
    owner.restore(origin_cns)
    owner.prepared.clear()
    owner.eye = eye
    body.restore(origin_body)
    pilot = ForceTracePilot(owner, ids, NoDirectPointDrive(), eye, coupling_enabled=False,
                            monitor_bodies=body_order[len(MOTOR_BODIES) + 1:], right_knee=knee, thermal=thermal)
    flight = make_episode(PitchBench(math.radians(tilt_deg)), body, pilot, polarity)
    recorder = recorder_factory(flight) if recorder_factory is not None else None
    trace = record(flight, steps, temperature_c=temperature_c, after_step=after_step,
                   capture=recorder.capture if recorder is not None else None)
    trace["observed_right_rgb"] = np.asarray(eye.frames)
    trace["vision_prepared_equilibrium"] = np.asarray(eye.samples)
    _, _, _, _, eligible, prepared = zip(*owner.prepared, strict=True)
    trace["ready"] = np.asarray(eligible)
    trace["prepared_mv"] = np.asarray(prepared)
    dt_s = float(owner.reference.dt) / 1000.
    if len(prepared) != steps * flight.neural_ticks or len(eye.samples) != round(len(prepared) * dt_s * 1000):
        raise ValueError("Causal neural or eye clocks were lost")
    predicted = trace["ready"] & (trace["prepared_mv"] > owner.reference.threshold)
    if not np.array_equal(predicted, trace["spikes"]):
        raise ValueError("Predicted point threshold phase differs from the actual events")
    if recorder is not None:
        recorder.close()
    if continue_episode is not None:
        continue_episode(flight)
    return trace


def run(args):
    started = time.monotonic()
    with np.load(args.optical_input, allow_pickle=False) as packet:
        optical = json.loads(packet["metadata"].item())
        peaks, direct, motion_to_lpi, opponent = (packet[name] for name in ("peaks", "direct", "lpi", "opponent"))
    rays, population, visual_sha = accepted_population(args.visual_worker, args.visual_parent)
    motion_count = population[1].shape[0]
    if (visual_sha != optical["vision_parent_sha256"] or optical["relay_body"] != RELAY
            or peaks.shape != (2,) or direct.shape != (motion_count,) or opponent.ndim != 1
            or motion_to_lpi.shape != (len(opponent), motion_count)
            or not all(x.dtype == np.float64 and np.isfinite(x).all() and (x >= 0.).all()
                       for x in (peaks, direct, motion_to_lpi, opponent)) or (peaks == 0.).any()):
        raise ValueError("Optical calibration does not match the archived detector and relay")
    matrices = direct, motion_to_lpi, opponent
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, TILT)
    origin_body = body.snapshot()
    neutral = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    knee = RightKneeInput(neutral.observe().right_knee_opening_rad, 2.)
    if args.preflight:
        eye = RelayEye(rays, population, matrices, peaks)

        class InspectEye:
            def advance(self, tick, observation, *, induction):
                if tick % 10 == 0:
                    eye.advance(tick // 10, observation.eyes.right_rgb)
                return MotorActivation()

        flight = episode(PitchBench(math.radians(TILT)), body, InspectEye(), 1)
        for _ in range(30):
            flight.advance()
        samples = np.asarray(eye.samples)
        if (samples.shape != (150, 3) or len(eye.frames) != 8
                or not np.isfinite(samples).all() or not samples[:, 0].any()):
            raise ValueError("The packaged eye did not produce the expected live relay input")
        print(json.dumps({"tilt_deg": TILT, "relay": RELAY, "eye_samples": len(samples),
                          "peak_prepared_equilibrium_mv": float(samples[:, 2].max())}), flush=True)
        return

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    candidate = load_candidate()
    if candidate["graph_id"] != GRAPH_ID:
        raise ValueError("The loaded right CPG profile belongs to a different graph")
    apply_candidate(ctx, candidate)
    ids = ctx["ids"]
    a, b = compact_indices(ids, (RELAY, DESCENDING))
    if (not ctx["row"][b] <= CSR_EDGE < ctx["row"][b + 1] or ctx["col"][CSR_EDGE] != a
            or ctx["counts"][CSR_EDGE] != CONTACTS or ctx["weight"][CSR_EDGE] != .02 * CONTACTS
            or CSR_EDGE in ctx["pairs"]["edge_ids"]):
        raise ValueError("The intervention must consume exactly the expected ordinary pair")
    rows = {}
    tape = None
    for arm in ARMS:
        cut = arm == "moving_edge_cut"
        if arm in ("moving", "moving_edge_cut"):
            if cut:
                ctx["weight"][CSR_EDGE] = 0.
            owner = RelayCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
            origin_cns = owner.checkpoint()
        eye = RelayEye(rays, population, matrices, peaks,
                       replay=tape if arm in ("moving_replay", "moving_edge_cut") else None)
        steps = round(DURATION_MS / (1000 * PitchBench.dt))
        rows[arm] = one_arm(owner, origin_cns, body, origin_body, knee, ids, eye,
                            -1 if arm == "reversed" else 1, steps)
        if arm == "moving":
            tape = rows[arm]["observed_right_rgb"]
        print(arm, {str(body): int(rows[arm]["spikes"][:, SELECTED.index(body)].sum())
                    for body in (RELAY, DESCENDING, 815678)}, flush=True)
        if arm == "moving_replay":
            del owner, origin_cns

    moves, rev, replay, cut = (rows[name] for name in ARMS)
    args.output.mkdir(parents=True, exist_ok=True)
    trace_file = args.output / "live_optical_relay_traces.npz"
    np.savez_compressed(trace_file, **{f"{arm}_{name}": value for arm, trace in rows.items()
                                      for name, value in trace.items()})
    exact_fields = {name: val.tobytes() == replay[name].tobytes() for name, val in moves.items()}
    if not all(exact_fields.values()) or moves["observed_right_rgb"].tobytes() != cut["observed_right_rgb"].tobytes():
        raise ValueError("Moving frames did not reproduce under exact replay and cut")
    if moves["observed_right_rgb"][0].tobytes() != rev["observed_right_rgb"][0].tobytes():
        raise ValueError("Direction conditions must share their initial gaze")
    if not np.array_equal(moves["vision_prepared_equilibrium"], cut["vision_prepared_equilibrium"]):
        raise ValueError("The native pair cut must preserve the optic drive")

    relay_index, dn_index = (SELECTED.index(body) for body in (RELAY, DESCENDING))
    first_edge_effect = first_delta(moves["prepared_mv"][:, dn_index], cut["prepared_mv"][:, dn_index], 1e-10)
    first_relay = np.flatnonzero(moves["spikes"][:, relay_index])
    if first_edge_effect is not None:
        if not first_relay.size or first_edge_effect != int(first_relay[0]) + owner.reference.delay + 1:
            raise ValueError("The cut did not isolate the delayed native relay effect")
        if not np.array_equal(moves["spikes"][:first_edge_effect, relay_index],
                              cut["spikes"][:first_edge_effect, relay_index]):
            raise ValueError("The optical relay changed before the targeted response")
    summaries = {}
    for arm, trace in rows.items():
        event_ticks = {str(body): np.flatnonzero(trace["spikes"][:, SELECTED.index(body)]).tolist()
                       for body in (*MOTOR_BODIES, RELAY, DESCENDING)}
        summaries[arm] = {
            "event_ticks": event_ticks,
            "relay_peak_prepared_mv": float(trace["prepared_mv"][:, relay_index].max()),
            "dn_peak_prepared_mv": float(trace["prepared_mv"][:, dn_index].max()),
            "final_pitch_deg": math.degrees(trace["bench"][-1, 2]),
        }
    data = {
        "scope": "Engineering transfer from the c/LPi43 input of LPT26, with a borrowed VS class voltage scale. "
                 "Native spikes, the published LPT26 to DNp26 pair and the ordinary physical body/lever loop. "
                 "No reinforcement, imposed spikes, added tonic drive on LPT26 or learning.",
        "graph_sha256": GRAPH_ID, "parent_cpg_sha256": CANDIDATE_SHA, "visual_parent_sha256": visual_sha,
        "optical_trace_sha256": optical["trace_sha256"], "projection_sha256": optical["projection_sha256"],
        "relay_equilibria_mv": VS_EQUILIBRIA_MV, "scale_component_peaks": peaks.tolist(),
        "direct_contacts": optical["direct_contacts"],
        "initial_body_sha256": sha256(origin_body.integration_f64_le).hexdigest(),
        "tilt_deg": TILT, "duration_ms": DURATION_MS, "body_order": SELECTED,
        "isolated_pair": [RELAY, DESCENDING, CONTACTS, CSR_EDGE],
        "clocks": {"neural_tick_ms": float(owner.reference.dt), "eye_sample_ms": 1,
                   "eye_exposure_ms": EXPOSURE_MS},
        "identical_moving_replay_fields": exact_fields,
        "moving_minus_reversed_optical_mean_100_300_ms": (
            moves["vision_prepared_equilibrium"][100:300] -
            rev["vision_prepared_equilibrium"][100:300]).mean(axis=0).tolist(),
        "first_dn_cut_prepared_delta_tick": first_edge_effect,
        "causal_dn_cut_peak_delta_mv": float(np.abs(moves["prepared_mv"][:, dn_index] -
                                                   cut["prepared_mv"][:, dn_index]).max()),
        "moving_reversed_physical": contrast(moves, rev),
        "moving_cut_physical": contrast(moves, cut),
        "arms": summaries,
        "trace_sha256": sha256(trace_file.read_bytes()).hexdigest(), "elapsed_s": time.monotonic() - started,
    }
    with (args.output / "live_optical_relay_result.json").open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output",
                 "optical-input"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
