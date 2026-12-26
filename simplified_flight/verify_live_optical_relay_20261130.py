"""Check saved physical and neural traces against an independent point response."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .resident_pilot import MOTOR_BODIES


ARMS = ("moving", "reversed", "moving_replay", "moving_edge_cut")
GRAPH_SHA = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
RELAY, DN = 11696, 515575
DELAY_TICKS, WEIGHT = 18, 185 * .02
DT_MS, TAU_M_MS, TAU_S_MS = .1, 20., 5.


def read_json(path):
    return json.loads(path.read_bytes())


def first_difference(left, right, *, epsilon=0.):
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    hits = np.flatnonzero((delta > epsilon).reshape(len(delta), -1).any(axis=1))
    return int(hits[0]) if hits.size else None


def expected_response(spikes):
    time = np.arange(len(spikes), dtype=np.float64) * DT_MS
    kernel = WEIGHT * TAU_S_MS / (TAU_M_MS - TAU_S_MS) * (
        np.exp(-time / TAU_M_MS) - np.exp(-time / TAU_S_MS))
    expected = np.zeros_like(time)
    expected[DELAY_TICKS:] = np.convolve(spikes, kernel)[:len(time) - DELAY_TICKS]
    return expected


def verify(output, launcher):
    result_path = output / "live_optical_relay_result.json"
    result = read_json(result_path)
    worker = read_json(output / "live_optical_relay_worker.json")
    provider = read_json(output / "provider_snapshot_strict.json")
    trace_path = output / "live_optical_relay_traces.npz"
    kernel = provider["kernel_before"]
    worker_sha = sha256(launcher.read_bytes()).hexdigest()
    if (provider["kernel_after"] != kernel or kernel["source_sha256_normalized_lf"] != worker_sha
            or kernel["ref"] != "trydotatwo/mukha-live-optical-relay-20261130"
            or kernel["current_version_number"] != 2 or kernel["is_private"] is not True
            or provider["raw_latest_status"].get("status") != "COMPLETE"
            or provider["all_output_pages_read"] is not True
            or not {result_path.name, trace_path.name, "live_optical_relay_worker.json"} <= set(provider["output_names"])
            or worker["worker_sha256"] != worker_sha
            or worker["backend"] != "cpu" or result["graph_sha256"] != GRAPH_SHA
            or result["isolated_pair"] != [RELAY, DN, 185, 19596721]
            or worker["result_sha256"] != sha256(result_path.read_bytes()).hexdigest()
            or result["trace_sha256"] != sha256(trace_path.read_bytes()).hexdigest()):
        raise ValueError("The result, worker, provider and trace do not describe the same experiment")
    with np.load(trace_path, allow_pickle=False) as archive:
        arms = {arm: {name: archive[f"{arm}_{name}"] for name in result["identical_moving_replay_fields"]}
                for arm in ARMS}
    move, reverse, replay, cut = (arms[arm] for arm in ARMS)
    for fields in arms.values():
        ready, voltage, spikes = (fields[field] for field in ("ready", "prepared_mv", "spikes"))
        if (ready.shape != (3500, len(result["body_order"])) or ready.dtype != np.bool_
                or fields["observed_right_rgb"].shape[:1] != (18,)
                or fields["vision_prepared_equilibrium"].shape != (350, 3)
                or not np.isfinite(voltage).all() or not np.array_equal(ready & (voltage > -45.), spikes)):
            raise ValueError("Saved clocks and threshold phase differ")
    if any(move[name].dtype != replay[name].dtype or move[name].shape != replay[name].shape
           or move[name].tobytes() != replay[name].tobytes() for name in move):
        raise ValueError("Saved moving and exact replay differ")
    for field in ("observed_right_rgb", "vision_prepared_equilibrium"):
        if move[field].tobytes() != cut[field].tobytes():
            raise ValueError(f"Moving and edge cut differ in {field}")
    relay, dn = map(result["body_order"].index, (RELAY, DN))
    events = move["spikes"][:, relay]
    observed = move["prepared_mv"][:, dn] - cut["prepared_mv"][:, dn]
    expected = expected_response(events)
    response_tick = first_difference(observed, np.zeros_like(observed), epsilon=1e-10)
    relay_event_ticks = np.flatnonzero(events)
    signature = None if not len(relay_event_ticks) else int(relay_event_ticks[0]) + DELAY_TICKS + 1
    if signature is not None and signature >= len(observed):
        signature = None
    if response_tick != signature or response_tick != result["first_dn_cut_prepared_delta_tick"]:
        raise ValueError("Saved response latency differs from the released event")
    motor_indices = [result["body_order"].index(body) for body in MOTOR_BODIES]
    physical, start, stop = {}, 100, 300
    for name, other in (("reversed", reverse), ("moving_edge_cut", cut)):
        physical[name] = {
            "first_motor_delta_tick": first_difference(move["spikes"][:, motor_indices],
                                                       other["spikes"][:, motor_indices]),
            "first_force_delta_tick": first_difference(move["force"], other["force"], epsilon=1e-12),
            "first_opening_delta_tick": first_difference(move["opening"], other["opening"], epsilon=1e-12),
            "max_stick_delta": float(np.abs(move["bench"][:, 1] - other["bench"][:, 1]).max()),
            "final_pitch_delta_deg": math.degrees(move["bench"][-1, 2] - other["bench"][-1, 2]),
        }
    direction = move["vision_prepared_equilibrium"][start:stop] - reverse["vision_prepared_equilibrium"][start:stop]
    return {
        "provider": kernel, "moving_replay_identical": True,
        "first_dn_pair_response_tick": response_tick,
        "moving_relay_spikes": int(events.sum()), "reversed_relay_spikes": int(reverse["spikes"][:, relay].sum()),
        "moving_dn_spikes": int(move["spikes"][:, dn].sum()), "reversed_dn_spikes": int(reverse["spikes"][:, dn].sum()),
        "peak_dn_pair_delta_mv": float(observed.max()),
        "peak_single_pair_prediction_mv": float(expected.max()),
        "max_single_pair_residual_mv": float(np.abs(observed - expected).max()),
        "single_pair_accounts_for_observed_dn_delta_at_1e_8_mv": bool(np.max(np.abs(observed - expected)) <= 1e-8),
        "direction_window_ms": [start, stop],
        "direction_difference_optic_means": direction.mean(axis=0).tolist(),
        "direction_difference_optic_minima": direction.min(axis=0).tolist(),
        "physical": physical,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("launcher", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.launcher), indent=2, allow_nan=False))
