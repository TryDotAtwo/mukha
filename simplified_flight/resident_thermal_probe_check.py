"""Compare held VP2 temperature inputs from one full MaleCNS flight snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_reinforcement import ALLOCATIONS, DT_S, VP2, AristaTonicProbe
from .flight_vision import FlightVision
from .pitch_bench import PitchBench
from .resident_pilot import MOTOR_BODIES, ResidentPilot
from .resident_pitch_check import CpuCircuit


BASELINE_C = 25.0
CONDITIONS = (("sham", BASELINE_C), ("cool", 20.0), ("warm", 30.0), ("sham_repeat", BASELINE_C))
PPL_BODIES = (11900, 11327)
PPL_RELAYS = (10175, 11921, 519866, 68086)
ADDITIONAL_RELAYS = (10736, 513175, 24146)
MONITORS = tuple(body for _, body, _ in VP2) + PPL_RELAYS + PPL_BODIES + (10118,)
READOUTS = MOTOR_BODIES + MONITORS
NEURAL_FIELDS = ("spikes", "point_voltage", "point_synapse")
POINT_DELAY = 18
TRACE_TOLERANCE = 1e-8


class HeldView:
    """Replay the projection of one actual cockpit eye exposure."""

    def __init__(self, vision, eyes):
        self.projection = vision.project(eyes)

    def project(self, eyes):
        return self.projection


def _acquire(flight, temperature, steps, *, readouts=READOUTS):
    start = flight.pilot.circuit.tick
    samples = {name: [] for name in (*NEURAL_FIELDS, "physical")}
    for _ in range(steps):
        pitch = flight.cockpit.observe().controls.pitch
        craft, body = flight.advance(temperature_c=temperature, induction=False)
        if craft.applied[1] != pitch:
            raise RuntimeError("applied pitch differs from the measured cockpit control")
        for name in NEURAL_FIELDS:
            samples[name].append(flight.pilot.last_trace[name].copy())
        samples["physical"].append([craft.time, flight.plant.pitch_rad, pitch,
                                    body.right_knee_rad, *flight.pilot.activation])
    trace = {name: np.concatenate(samples[name]) for name in NEURAL_FIELDS}
    trace["physical"] = np.asarray(samples["physical"], dtype=np.float64)
    expected = (steps * flight.neural_ticks, len(readouts))
    if flight.pilot.circuit.tick != start + expected[0] or any(
        trace[name].shape != expected or not np.isfinite(trace[name]).all() for name in NEURAL_FIELDS
    ):
        raise RuntimeError("thermal probe trace disagrees with the model clock or monitor set")
    return trace


def run_branches(flight, *, adapt_steps, probe_steps, readouts=READOUTS, conditions=CONDITIONS):
    """Advance through the normal body clock, then branch from the same snapshot."""
    if min(adapt_steps, probe_steps) < 1:
        raise ValueError("thermal check needs a nonempty baseline and probe")
    reference = _acquire(flight, BASELINE_C, adapt_steps, readouts=readouts)
    parent = flight.checkpoint()
    traces = {"common_25c": reference}
    for name, temperature in conditions:
        flight.restore(parent)
        traces[name] = _acquire(flight, temperature, probe_steps, readouts=readouts)
    return parent.pilot.tick, traces


def _first(mask, start_tick):
    offsets = np.flatnonzero(mask)
    return None if not len(offsets) else start_tick + int(offsets[0])


def summarize(traces, start_tick, thermal, *, readouts=READOUTS, conditions=CONDITIONS, relays=PPL_RELAYS):
    sham = traces["sham"]
    replay = all(sham[key].dtype == traces["sham_repeat"][key].dtype and
                 sham[key].shape == traces["sham_repeat"][key].shape and
                 sham[key].tobytes() == traces["sham_repeat"][key].tobytes() for key in sham)
    duration = len(sham["spikes"]) * DT_S
    summary = {}
    for name, temperature in conditions:
        branch = traces[name]
        spikes = branch["spikes"]
        different = spikes != sham["spikes"]
        voltage = branch["point_voltage"] - sham["point_voltage"]
        synapse = branch["point_synapse"] - sham["point_synapse"]
        bodies = {}
        for index, body in enumerate(readouts):
            v_delta = voltage[:, index]
            spikes_here = int(spikes[:, index].sum())
            bodies[str(body)] = {
                "spikes": spikes_here,
                "rate_hz": spikes_here / duration,
                "first_spike_tick": _first(spikes[:, index], start_tick),
                "first_spike_difference_tick": _first(different[:, index], start_tick),
                "first_synapse_difference_tick": _first(abs(synapse[:, index]) > TRACE_TOLERANCE, start_tick),
                "first_voltage_difference_tick": _first(abs(v_delta) > TRACE_TOLERANCE, start_tick),
                "voltage_delta_mv_min_max": [float(v_delta.min()), float(v_delta.max())],
            }
        targets = thermal.target_hz(temperature)
        sides = {}
        for side in ("L", "R"):
            positions = [i for i, (_, _, value) in enumerate(VP2) if value == side]
            selected = [len(MOTOR_BODIES) + i for i in positions]
            nodes = spikes[:, selected]
            simultaneous = nodes.sum(axis=1)
            tick = _first(different[:, selected].any(axis=1), start_tick)
            pre_spike_end = len(spikes) if tick is None else tick - start_tick
            pre_spike = voltage[:pre_spike_end, selected]
            sides[side] = {
                "observed_sum_rate_hz": float(nodes.sum()) / duration,
                "isolated_target_sum_rate_hz": sum(targets[i] for i in positions),
                "coincident_spike_ticks": int(np.count_nonzero(simultaneous > 1)),
                "first_spike_difference_tick": tick,
                "mean_voltage_delta_before_spike_difference_mv": (
                    float(pre_spike.mean()) if len(pre_spike) else None
                ),
            }
        relay_indices = [readouts.index(body) for body in relays]
        source = different[:, len(MOTOR_BODIES):len(MOTOR_BODIES) + len(VP2)]
        sources_early = source[:-2 * POINT_DELAY].any()
        relays_early = different[:-POINT_DELAY, relay_indices].any()
        summary[name] = {
            "temperature_c": temperature,
            "vp2_sides": sides,
            "readouts": bodies,
            "source_spike_difference_with_two_delays_left": bool(sources_early),
            "named_relay_spike_difference_that_can_arrive_in_window": bool(relays_early),
            "named_relay_route_unchanged_on_observed_window": (
                bool(replay and sources_early and not relays_early) if name in ("warm", "cool") else None
            ),
        }
    return {"sham_replay_bitwise": replay, "probe_duration_s": duration, "cases": summary}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, create_circuit, load_graph

    clock = time.monotonic()
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / "body_ids.npy")
    if args.backend == "cpu":
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        body_ids = ctx["ids"]
        circuit = CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library,
                             sparse_point_route=args.apl_native_library is not None)
        del ctx
    else:
        circuit = create_circuit(args.graph_dir, args.pairs, args.library_dir, True, args.boundary_dir)
        body_ids = np.load(args.graph_dir / "body_ids.npy", mmap_mode="r", allow_pickle=False)

    try:
        thermal = AristaTonicProbe(body_ids, allocation=args.allocation)
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True)
        extra = ADDITIONAL_RELAYS if args.extended_relay_probe else ()
        monitors = (*MONITORS, *extra)
        readouts = (*MOTOR_BODIES, *monitors)
        conditions = tuple(item for item in CONDITIONS if item[0] != "cool") if extra else CONDITIONS
        pilot = ResidentPilot(circuit, body_ids, vision, thermal=thermal, monitor_bodies=monitors)
        flight = EmbodiedFlight(PitchBench(0.0), body, pilot, (5., 3.))
        pilot.projector = HeldView(vision, flight.eyes)
        start_tick, traces = run_branches(flight, adapt_steps=args.adapt_steps, probe_steps=args.probe_steps,
                                          readouts=readouts, conditions=conditions)
        result = summarize(traces, start_tick, thermal, readouts=readouts, conditions=conditions,
                           relays=(*PPL_RELAYS, *extra))
        args.output.mkdir(parents=True, exist_ok=True)
        trace_path = args.output / "thermal_traces.npz"
        np.savez_compressed(trace_path, **{f"{label}_{key}": values for label, trace in traces.items()
                                          for key, values in trace.items()})
        result.update({
            "scope": "acute_held_vp2_full_graph",
            "backend": args.backend,
            "apl": "on",
            "graph_sha256": GRAPH_ID,
            "graph_nodes": len(body_ids),
            "graph_pairs": 25_587_572,
            "vision_identity": vision.identity,
            "vision_input": "frozen actual neutral cockpit exposure",
            "allocation": args.allocation,
            "common_baseline_temperature_c": BASELINE_C,
            "probe_start_tick": start_tick,
            "ordinary_point_delay_ticks": POINT_DELAY,
            "trace_difference_tolerance": TRACE_TOLERANCE,
            "readout_body_ids_in_order": readouts,
            "ppl_bodies": PPL_BODIES,
            "ppl_relay_bodies": (*PPL_RELAYS, *extra),
            "right_tibia_motor_bodies": MOTOR_BODIES,
            "physical_columns": ("time_s", "pitch_rad", "applied_pitch", "right_knee_rad",
                                 "extensor_activation", "flexor_activation"),
            "induction": False,
            "learning_tested": False,
            "retention_tested": False,
            "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            "wall_s": time.monotonic() - clock,
        })
        (args.output / "thermal_result.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    finally:
        circuit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "receptor-table", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--allocation", choices=ALLOCATIONS, default="per_arista")
    parser.add_argument("--adapt-steps", type=int, default=14)
    parser.add_argument("--probe-steps", type=int, default=3)
    parser.add_argument("--apl-native-library", type=Path)
    parser.add_argument("--extended-relay-probe", action="store_true")
    args = parser.parse_args()
    if args.apl_native_library is not None and args.backend != "cpu":
        parser.error("--apl-native-library requires --backend cpu")
    if not (1 <= args.adapt_steps <= 160 and 1 <= args.probe_steps <= 160):
        parser.error("expected common adaptation and probe of 1 to 160 vehicle steps each")
    result = run(args)
    return 0 if result["sham_replay_bitwise"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
