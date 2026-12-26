"""Observe the signed flexion route in the archived combined right-motor episode."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .loaded_pitch_visual_check import ForceTracePilot, force_totals, record
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_cpg_context_check import (
    CANDIDATE_SHA, READOUTS, TILT, apply_candidate, load_candidate,
)
from .resident_passive_pitch_check import episode
from .resident_pilot import MOTOR_BODIES, RightKneeInput, compact_indices
from .resident_right_motor_margin_check import BIAS_EQUILIBRIUM_MV, EDGE, MOTOR, STEPS, BiasedMotorCircuit
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


ARCHIVE_SHA = "bdc326cd800cc6272fb2bd540c0b56e76772e513f1be63b0066237e0410da6df"
VISUAL_SHA = "f50202b3c2374b484f9fbd85de8c28f0b439f9812f35369dd65da56ab059eb82"
SELECTED = (*READOUTS, 11117, 36918, 520194, 13805, 800501, 40829, 10264, 515575, 800073, 800147,
            11696, 12973, 11077, 64618)
ROUTE_ROWS = (
    (11117, 36918, 106, 8281969),
    (36918, 520194, 210, 20166816),
    (520194, 13805, 121, 2598555),
    (36918, 13805, 27, 2598346),
    (13805, 810098, 21, 24258758),
    (40829, 10264, 32, 364141),
    (10264, 800073, 19, 22276240),
    (800073, 815678, 80, 24666860),
)
ABS_TOL = {"point_voltage": 1e-10, "vs_used": 1e-10, "opening": 1e-10,
           "force": 1e-8, "activation": 1e-10, "bench": 1e-10}
EXPECTED_EXTENSOR_TICK = 747
WINDOW_SECONDS = .1


class ObservedMotorCircuit(BiasedMotorCircuit):
    def __init__(self, ctx, boundary_dir, *, apl_native_library, cuda_toolkit_bin=None):
        super().__init__(ctx, boundary_dir, apl_native_library=apl_native_library, cuda_toolkit_bin=cuda_toolkit_bin)
        self.prepared = []
        self.record_prepared = True
        self.observation_count = len(SELECTED)

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if (point_inputs.shape[0] != 1 or start_tick != self.tick
                or len(observe_nodes) != self.observation_count):
            raise ValueError("Readiness observation expects one ordinary live tick in the combined episode")
        if not self.record_prepared:
            return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        ref = self.reference
        nodes = np.asarray(observe_nodes, dtype=np.intp)
        if self._cuda is None:
            voltage, synapse, ready_at = ref.point_voltage[nodes], ref.point_synapse[nodes], ref.ready_at[nodes]
        else:
            voltage, synapse, ready_at = self._cuda.read_point_state(nodes)
        ready = ref.ordinary[nodes] & (start_tick >= ready_at)
        predicted = ref.rest + ref.a * (voltage - ref.rest) + ref.c * synapse
        output = super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        self.prepared.append((start_tick, voltage, synapse, ready_at, ready, predicted))
        return output


def archive_fields(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("The combined arm requires the exact archived right-motor NPZ")
    with np.load(BytesIO(raw), allow_pickle=False) as values:
        return {name.removeprefix("combined_"): values[name]
                for name in values.files if name.startswith("combined_")}


def compare_archive(traces, archive):
    compared = {}
    if traces.keys() != archive.keys():
        raise ValueError("Archive and live trace fields differ")
    for field, actual in traces.items():
        expected = archive[field]
        if field in {"spikes", "point_voltage"}:
            actual = actual[:, :len(READOUTS)]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"Archive and live trace shape or type differs for {field}")
        exact = actual.tobytes() == expected.tobytes()
        tolerance = ABS_TOL.get(field)
        max_error = None if tolerance is None else float(np.max(np.abs(actual - expected)))
        if max_error is not None and not math.isfinite(max_error):
            raise ValueError(f"Nonfinite archived-trace difference for {field}")
        compared[field] = {
            "same_bytes": exact, "max_absolute_error": max_error, "absolute_tolerance": tolerance,
            "pass": exact if tolerance is None else max_error <= tolerance,
        }
    return compared


def summarize(traces, prepare, threshold, dt):
    readout = {}
    for index, body in enumerate(SELECTED):
        events = np.flatnonzero(traces["spikes"][:, index])
        eligible = np.flatnonzero(prepare["ready"][:, index])
        peak = (int(eligible[np.argmax(prepare["prepare_candidate_mv"][eligible, index])])
                if eligible.size else None)
        peak_voltage = None if peak is None else float(prepare["prepare_candidate_mv"][peak, index])
        readout[str(body)] = {
            "event_ticks": events.tolist(),
            "event_counts_by_50_ms_half": [int(np.count_nonzero(events * dt < .05)),
                                           int(np.count_nonzero(events * dt >= .05))],
            "initial_finished_voltage_mv": float(prepare["prior_finished_mv"][0, index]),
            "initial_point_synapse": float(prepare["prior_point_synapse"][0, index]),
            "initial_ready_at_tick": int(prepare["ready_at"][0, index]),
            "eligible_ticks": int(eligible.size),
            "peak_eligible_prepare_tick": peak,
            "peak_eligible_prepare_mv": peak_voltage,
            "threshold_minus_peak_eligible_mv": None if peak is None else threshold - peak_voltage,
        }
    return readout


def run(args):
    clock = time.monotonic()
    archived = archive_fields(args.archive_trace)
    candidate = load_candidate()
    rays, population, visual_sha = accepted_population(args.visual_worker, args.visual_parent)
    if visual_sha != VISUAL_SHA:
        raise ValueError("The optical population differs from the archived combined arm")
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, TILT)
    origin = body.snapshot()
    pose = body.observe()
    loaded_force = force_totals(pose.pitch_contact_normal_force_model_units)
    start_fields = {"opening": pose.right_knee_opening_rad, "force": loaded_force,
                    "bench": (pose.tick, pose.controls.pitch)}
    for field, observed in start_fields.items():
        prior = archived[field][0]
        if field == "bench":
            prior = prior[:2]
        if not np.allclose(observed, prior, rtol=0., atol=ABS_TOL[field]):
            raise ValueError(f"Loaded body differs from archive at start for {field}: {observed} vs {prior}")
    if origin.tick != 0 or loaded_force[0] != 0. or not loaded_force[1] > 0.:
        raise ValueError("The preloaded right extensor face is not engaged at tick zero")
    neutral = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    knee = RightKneeInput(neutral.observe().right_knee_opening_rad, 2.)
    print("Archived +12 degree body start matched:", start_fields, flush=True)
    if args.preflight:
        return

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    if GRAPH_ID != candidate["graph_id"]:
        raise ValueError("The calibration comes from a different graph")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids, ptr, columns, counts = (ctx[name] for name in ("ids", "row", "col", "counts"))
    for pre, post, count, edge in ROUTE_ROWS:
        source, target = compact_indices(ids, (pre, post))
        if not ptr[target] <= edge < ptr[target + 1] or columns[edge] != source or counts[edge] != count:
            raise ValueError(f"Diagnostic observation is incompatible with pinned CSR pair {edge}")
    if EDGE not in map(tuple, apply_candidate(ctx, candidate)):
        raise ValueError("The archived extensor edge is not in the pinned CPG candidate")
    circuit = ObservedMotorCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
    circuit.delta_mv = circuit.drive_mv
    del ctx
    body.restore(origin)
    pilot = ForceTracePilot(circuit, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                            coupling_enabled=True, monitor_bodies=SELECTED[len(MOTOR_BODIES) + 1:],
                            right_knee=knee)
    flight = episode(PitchBench(math.radians(TILT)), body, pilot, 1)
    dt_s = float(circuit.reference.dt) / 1000.
    expected_ticks = STEPS * flight.neural_ticks
    if not math.isclose(expected_ticks * dt_s, WINDOW_SECONDS, rel_tol=0., abs_tol=1e-12):
        raise ValueError("This measurement expects exactly 100 ms of model time")
    traces = record(flight, STEPS)
    names = ("tick", "prior_finished_mv", "prior_point_synapse", "ready_at", "ready", "prepare_candidate_mv")
    prepare = {name: np.asarray(values)
               for name, values in zip(names, zip(*circuit.prepared, strict=True), strict=True)}
    threshold = float(circuit.reference.threshold)
    if len(prepare["tick"]) != expected_ticks:
        raise ValueError("The recorded window did not complete the expected ticks")
    predicted_spike = prepare["ready"] & (prepare["prepare_candidate_mv"] > threshold)
    phase_disagreement = np.argwhere(predicted_spike != traces["spikes"])
    archive_check = compare_archive(traces, archived)
    readout = summarize(traces, prepare, threshold, dt_s)
    reproduction = (all(item["pass"] for item in archive_check.values())
                    and not phase_disagreement.size
                    and readout[str(MOTOR)]["event_ticks"] == [EXPECTED_EXTENSOR_TICK])
    args.output.mkdir(exist_ok=True, parents=True)
    trace_path = args.output / "signed_flexion_readiness_traces.npz"
    np.savez_compressed(trace_path, **traces, **prepare)
    result = {
        "scope": "Readiness observation of one archived working point. Live eyes drive the existing VS to "
                 "DNOVS2 adapter. The two relay routes are observed ordinary point cells, with no new optical "
                 "relay input or route sign substitution. Existing tonic DNg100 input and extensor bias only. "
                 "No prescribed spike train, heat, induction or new gain.",
        "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": len(columns),
        "parent_cpg_sha256": CANDIDATE_SHA, "visual_parent_sha256": visual_sha, "archive_trace_sha256": ARCHIVE_SHA,
        "bias_equilibrium_mv": BIAS_EQUILIBRIUM_MV, "initial_pitch_deg": TILT,
        "initial_body_integration_sha256": sha256(origin.integration_f64_le).hexdigest(),
        "initial_observables": start_fields, "csr_observation_rows": ROUTE_ROWS, "readout_bodies": SELECTED,
        "threshold_mv": threshold, "dt_s": dt_s, "readout": readout, "archive_match_fields": archive_check,
        "first_phase_disagreement_tick_column": phase_disagreement[0].tolist() if phase_disagreement.size else None,
        "archived_episode_reproduced": reproduction, "trace_sha256": sha256(trace_path.read_bytes()).hexdigest(),
        "wall_s": time.monotonic() - clock,
    }
    with (args.output / "signed_flexion_readiness_result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")
    if not reproduction:
        raise RuntimeError("Archived working-point control or live prepare phase failed; see result and traces")
    print({body: readout[str(body)] for body in (36918, 520194, 13805, 810098)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "archive-trace", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
