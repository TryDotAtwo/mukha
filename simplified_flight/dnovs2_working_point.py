"""Probe DNOVS2 spike sensitivity to archived live VS voltages, without a motor."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DT_MS = 0.1
TAU_MS = 20.0
THRESHOLD_FROM_RESET_MV = 7.0
REFRACTORY_TICKS = 22
BASELINE_PERIODS = (667, 333, 200)
TRANSFER_FRACTIONS = (0.0, 0.25, 0.5, 0.75)
PROBE_TICKS = (1000, 3000)
TRACE_SHA256 = "53ca4eb31cb912d797e3b0d6ccc4dbf6b06bcaf5854bd098416627802528319e"
ARMS = tuple(f"{pitch}_{arm}" for pitch in ("+1", "-1")
             for arm in ("moving", "reverse", "still", "blank"))


def read_source(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TRACE_SHA256:
        raise ValueError(f"Expected pinned live VS input; found {digest}")
    with np.load(path, allow_pickle=False) as archive:
        traces = np.stack([archive[f"{arm}_vs_mv"] for arm in ARMS])
    if traces.shape != (8, 350) or not np.isfinite(traces).all():
        raise ValueError("Expected eight finite 350-ms VS voltage traces")
    # Start at quiet source. The latest completed 1-ms sample is available to
    # the following 1-ms interval. Never feed future source samples to the DN.
    causal_samples = np.pad(traces[:, :-1], ((0, 0), (1, 0)))
    return np.repeat(causal_samples, 10, axis=1)


def spike_probe(source, transfer, period):
    """Return phase-by-arm probe counts and spike ticks from one common phase."""
    q = math.exp(-DT_MS / (TAU_MS * (1.0 - transfer)))
    if period is None:
        phases = np.array([0], dtype=np.int64)
        ready = np.zeros((1, source.shape[0]), dtype=np.int64)
        tonic = 0.0
        prepared = np.zeros(ready.shape)
    else:
        phases = np.arange(1, period + 1)
        ready = np.broadcast_to(REFRACTORY_TICKS - phases[:, None],
                                (period, source.shape[0])).copy()
        steps = period - REFRACTORY_TICKS - 0.5
        tonic = THRESHOLD_FROM_RESET_MV / -math.expm1(math.log(q) * steps)
        elapsed = np.maximum(0, phases - REFRACTORY_TICKS)
        prepared = np.broadcast_to(tonic * (1.0 - q**elapsed[:, None]), ready.shape).copy()

    drive = (1.0 - q) * (tonic + transfer * source)
    counts = np.zeros(ready.shape, dtype=np.int16)
    representative_index = 0 if period is None else period // 2 - 1
    events = np.zeros(source.shape, dtype=np.bool_)
    for tick, current in enumerate(drive.T):
        eligible = tick >= ready
        spikes = eligible & (prepared > THRESHOLD_FROM_RESET_MV)
        if PROBE_TICKS[0] <= tick < PROBE_TICKS[1]:
            counts += spikes
        events[:, tick] = spikes[representative_index]
        ready[spikes] = tick + REFRACTORY_TICKS
        # No integration during refractoriness or on the spike/reset tick.
        prepared = np.where(eligible & ~spikes, q * prepared + current, 0.0)
    sampled_phase = int(phases[representative_index])
    return counts, events, tonic, sampled_phase


def summarize(counts, events, tonic, phase, period, transfer):
    pairs = ((0, 2, -1), (1, 2, 1), (4, 6, 1), (5, 6, -1))
    seconds = (PROBE_TICKS[1] - PROBE_TICKS[0]) * DT_MS / 1_000.0
    differences = {}
    for arm, still, sign in pairs:
        delta = counts[:, arm] - counts[:, still]
        aligned = sign * delta
        differences[f"{ARMS[arm]}_minus_still"] = {
            "mean_rate_delta_hz": float(delta.mean() / seconds),
            "count_delta_range": [int(delta.min()), int(delta.max())],
            "expected_sign": sign,
            "phase_fraction_expected": float((aligned > 0).mean()),
            "phase_fraction_zero": float((aligned == 0).mean()),
            "phase_fraction_opposite": float((aligned < 0).mean()),
        }
    return {
        "tonic_equilibrium_mv_from_reset": tonic,
        "transfer_fraction": transfer,
        "loaded_tau_ms": TAU_MS * (1.0 - transfer),
        "baseline_period_ticks": period,
        "baseline_rate_hz": None if period is None else 1_000.0 / (period * DT_MS),
        "phase_count": int(counts.shape[0]),
        "representative_phase_ticks": phase,
        "representative_tick_counts": dict(zip(ARMS, events.sum(axis=1).tolist())),
        "phase_mean_probe_rates_hz": dict(zip(ARMS, (counts.mean(axis=0) / seconds).tolist())),
        "moving_and_reverse_minus_still": differences,
    }


def run(source_path, profile_path):
    traces = read_source(source_path)
    arrays = {}
    trials = {}
    for period in (None, *BASELINE_PERIODS):
        for transfer in TRANSFER_FRACTIONS:
            case = f"{period if period is not None else 'quiet'}_k{transfer:g}"
            counts, events, tonic, phase = spike_probe(traces, transfer, period)
            if period is None and (counts.any() or events.any()):
                raise AssertionError("Quiet input unexpectedly crossed threshold")
            if transfer == 0 and (np.any(counts != counts[:, :1]) or np.any(events != events[:1])):
                raise AssertionError("Cut condition depended on the visual input")
            if period is not None:
                blank_gaps = np.diff(np.flatnonzero(events[3]))
                if len(blank_gaps) == 0 or np.any(blank_gaps != period):
                    raise AssertionError("Baseline did not recover the configured spike period")
            arrays[f"{case}_counts"] = counts
            arrays[f"{case}_representative_events"] = events
            trials[case] = summarize(counts, events, tonic, phase, period, transfer)
    result = {
        "schema": "mukha.dnovs2-scalar-working-point.v1",
        "scope": "Isolated conditional DNOVS2 calculation from live VS traces. Engineering "
                 "transfer and tonic operating points. No connected brain or motor run.",
        "source_sha256": TRACE_SHA256,
        "point_profile_source_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "tick_ms": DT_MS,
        "refractory_ticks": REFRACTORY_TICKS,
        "probe_ticks_start_end_exclusive": list(PROBE_TICKS),
        "input_sample_delay_ticks": 10,
        "arm_order": list(ARMS),
        "trials": trials,
    }
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("point_profile", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("arrays", type=Path)
    args = parser.parse_args()
    result, arrays = run(args.source, args.point_profile)
    np.savez_compressed(args.arrays, **arrays)
    result["arrays_sha256"] = hashlib.sha256(args.arrays.read_bytes()).hexdigest()
    args.summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
