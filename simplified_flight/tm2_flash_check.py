"""Check three MaleCNS L2-to-Tm2 pairs on matched gray, light and dark frames."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES


PROJECTIONS = ((22775, 48191, 150), (24124, 50978, 136), (24137, 51402, 128))
PULSE_TICKS, TAIL_TICKS, SPLIT = 250, 100, 28
FLOOR_MV = 1e-10


def frame(tick, level):
    pixels = np.full((96, 192, 3), level, dtype=np.float32)
    pixels.flags.writeable = False
    return EyeFrame(tick, pixels, pixels)


def join(left, right):
    return {field: np.concatenate((values, right[field])) for field, values in left.items()}


def run(args):
    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    body_ids = args.graph_dir / "body_ids.npy"
    vision = FlightVision.from_files(args.receptor_table, body_ids)
    gray = frame(0, .5)
    eyes = {"gray": gray, "light": frame(0, .75), "dark": frame(0, .25)}
    tail_eyes = frame(PULSE_TICKS, .5)
    projector = AdaptedFlightVision(vision, gray, baseline_scope="uniform 0.5 linear RGB")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, tm2_projections=PROJECTIONS,
                                 cuda_toolkit_bin=args.cuda_toolkit_bin)
    del ctx
    l2 = tuple(row[0] for row in PROJECTIONS)
    tm2 = tuple(row[1] for row in PROJECTIONS)
    traces = {}
    try:
        if circuit.reference.dt != .1:
            raise ValueError("the flash protocol requires 0.1 ms neural ticks")
        pilot = circuit.make_pilot(monitor_bodies=l2 + tm2)
        start = pilot.checkpoint()

        def observe(eye, tick, length):
            pilot.advance_held(tick, eye, 25., length, induction=False)
            return pilot.last_trace

        def tail():
            return observe(tail_eyes, PULSE_TICKS, TAIL_TICKS)

        for name, enabled in (("gray", True), ("light", True), ("light", False),
                              ("dark", True), ("dark", False)):
            pilot.restore(start)
            circuit.set_tm2_enabled(enabled)
            pulse = observe(eyes[name], 0, PULSE_TICKS)
            traces[name, enabled] = join(pulse, tail())
        pilot.restore(start)
        prefix = observe(eyes["light"], 0, SPLIT)
        split = pilot.checkpoint()
        pending = [int(np.count_nonzero(getattr(split.circuit, key).history !=
                                       getattr(start.circuit, key).history)) for key in ("ort", "tm2")]
        pilot.restore(split)
        suffix = observe(eyes["light"], SPLIT, PULSE_TICKS - SPLIT)
        restored = join(join(prefix, suffix), tail())
        restore_exact = all(values.tobytes() == traces["light", True][key].tobytes()
                            for key, values in restored.items())
        delay = circuit.reference.delay
        ort_hashes = [owner.config_sha256 for owner in (circuit.ort, circuit.tm2)]
        replaced_edges = list(circuit.tm2_edges)
    finally:
        circuit.close()

    earliest = 2 * delay + 1
    gray_v = traces["gray", True]["point_voltage"]
    report, contrasts = {}, {}
    gray_stays = bool(np.max(np.abs(gray_v - gray_v[0])) <= FLOOR_MV)
    for name, sign in (("light", -1), ("dark", 1)):
        intact, cut = (traces[name, enabled]["point_voltage"] for enabled in (True, False))
        l2_delta = intact[:, -6:-3] - gray_v[:, -6:-3]
        tm2_delta = intact[:, -3:] - cut[:, -3:]
        contrasts[f"{name}_tm2_intact_minus_cut_mv"] = tm2_delta
        hits = [np.flatnonzero(np.abs(col) > FLOOR_MV) for col in tm2_delta.T]
        first = [int(ticks[0]) if len(ticks) else None for ticks in hits]
        signed_l2 = np.all(sign * l2_delta[PULSE_TICKS - 1] > FLOOR_MV)
        signed_tm2 = np.all(sign * tm2_delta[PULSE_TICKS - 1] > FLOOR_MV)
        cut_matches_l2 = np.array_equal(intact[:, -6:-3], cut[:, -6:-3])
        passed = (all(tick is not None and tick >= earliest for tick in first)
                  and signed_l2 and signed_tm2 and cut_matches_l2)
        report[name] = {"first_tm2_path_difference_tick": first,
                        "l2_relative_to_gray_at_pulse_end_mv": l2_delta[PULSE_TICKS - 1].tolist(),
                        "tm2_intact_minus_cut_at_pulse_end_mv": tm2_delta[PULSE_TICKS - 1].tolist(),
                        "matched_l2_with_cut": cut_matches_l2, "sign_and_delay_supported": bool(passed)}
    passed = gray_stays and restore_exact and all(pending) and all(row["sign_and_delay_supported"]
                                                                for row in report.values())
    args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output / "tm2_traces.npz"
    np.savez_compressed(trace, **contrasts, **{f"{name}_{'on' if enabled else 'cut'}_{field}": values
                                             for (name, enabled), row in traces.items() for field, values in row.items()})
    result = {"scope": "Fixed graded L2→Tm2 hypothesis, full MaleCNS with APL, uniform uncalibrated RGB flashes",
              "graph_sha256": GRAPH_ID, "graph_objects": len(circuit.body_ids),
              "gpu": torch.cuda.get_device_name(), "projector": projector.metadata(),
              "graded_config_sha256": ort_hashes, "projections": PROJECTIONS, "csr_edge_ids": replaced_edges,
              "readout_body_ids": MOTOR_BODIES + l2 + tm2, "rgb_gray_light_dark": [.5, .75, .25],
              "pulse_ms": 25, "tail_ms": 10, "delay_ticks_per_route": delay, "induction": False,
              "earliest_causal_tm2_tick": earliest, "gray_stays_at_equilibrium": gray_stays,
              "split_tick": SPLIT, "split_pending_entries_ort_tm2": pending, "split_trace_bitwise": restore_exact,
              "conditions": report, "engineering_pass": passed, "physiological_acceptance": False,
              "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest()}
    (args.output / "tm2_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "receptor-table", "l1-edges", "l2-edges",
                 "cuda-toolkit-bin", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    result = run(parser.parse_args())
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["engineering_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
