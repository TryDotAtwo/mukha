"""Matched-background conditional replay of saved right-eye DNOVS2 spikes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


TRACE_SHA = "e39efd31c0fb81d261e7aa8795cb892946eccfa8d91c1703e5849b83a715c2f2"
RESULT_SHA = "f4a3f80c2d3807536cccab20bdc021f614eb80218e8e9b53da4cd0687d00a433"
DT_MS = .1
DELAY = 18
REFRACTORY = 22
REST, THRESHOLD = -52., -45.
A, B = math.exp(-DT_MS / 20.), math.exp(-DT_MS / 5.)
C = (A - B) / 3.
CONTACT_WEIGHT = .02
BURN_IN = 2000
ARMS = ("positive", "positive_cut", "negative")
RELAY = 902476
VISUAL = (11872, RELAY, 103, 24868989)
SMALL_RELAYS = ((11872, 821195, 5, 24810553), (11872, 817309, 4, 24733981),
                (11872, 73753, 6, 13077887))
# Six largest consensus ACh inputs to this relay outside the visual DN,
# from the pinned graph. Counts and edge identity are checked on every load.
BACKGROUND = ((805112, RELAY, 181, 24869319), (13212, RELAY, 106, 24869003),
              (11177, RELAY, 79, 24868980), (800341, RELAY, 76, 24869185),
              (15457, RELAY, 66, 24869031), (521262, RELAY, 64, 24869159))
# Test floor, moderate and high inputs in the unmodified runtime units.
# The periods and synchrony classes are engineering sensitivity cases.
PERIODS = (400, 200, 100, 67)


def validate_inputs(folder, pairs_path):
    from male_cns_artificial_profile_20261122 import GRAPH_FILES, PAIRS_SHA, require_sha

    for name, digest in GRAPH_FILES.items():
        require_sha(folder / name, digest, "MaleCNS graph")
    ids, rows, columns, weights = (
        np.load(folder / name, mmap_mode="r", allow_pickle=False)
        for name in ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy")
    )
    require_sha(pairs_path, PAIRS_SHA, "local contact partition")
    with np.load(pairs_path, allow_pickle=False) as arrays:
        verify_edges(ids, rows, columns, weights, arrays["edge_ids"])


def verify_edges(ids, rows, columns, weights, selected):
    for pre, post, contacts, edge in (VISUAL, *SMALL_RELAYS, *BACKGROUND):
        source, target = np.searchsorted(ids, [pre, post])
        if (ids[source] != pre or ids[target] != post or not rows[target] <= edge < rows[target + 1]
                or columns[edge] != source or weights[edge] != contacts or edge in selected):
            raise ValueError(f"ordinary graph edge changed for {pre} to {post}")


def visual_arrivals(events, contacts, ticks):
    arrivals = np.zeros(ticks)
    delivery = np.asarray(events, dtype=np.int64) + DELAY
    arrivals[delivery[delivery < ticks]] = CONTACT_WEIGHT * contacts
    return arrivals


def replay(visual, contacts, period=None, staggered=False, *, burn=BURN_IN):
    """Keep independent backgrounds identical across the three visual arms."""
    phases = np.arange(1 if period is None else period)
    shape = (visual.shape[1], len(phases))
    voltage, synapse = np.full(shape, REST), np.zeros(shape)
    ready = np.full(shape, -burn, dtype=np.int64)
    spikes = np.zeros((len(visual), *shape), dtype=np.bool_)
    saved_v, saved_s = np.empty(spikes.shape), np.empty(spikes.shape)
    if period is not None:
        intervals = period * np.arange(len(contacts)) // len(contacts) if staggered else np.zeros(len(contacts))
        common = np.zeros(period)
        np.add.at(common, np.asarray(intervals, dtype=np.intp), CONTACT_WEIGHT * np.asarray(contacts))
    for tick in range(-burn, len(visual)):
        allowed = tick >= ready
        v = REST + A * (voltage - REST) + C * synapse
        fired = allowed & (v > THRESHOLD)
        background = 0. if period is None else common[(tick - DELAY - phases) % period]
        arrival = 0. if tick < 0 else visual[tick, :, None]
        voltage = np.where(fired, REST, np.where(allowed, v, voltage))
        synapse = np.where(fired, 0., np.where(allowed, B * synapse + arrival + background, synapse))
        ready[fired] = tick + REFRACTORY
        if tick >= 0:
            spikes[tick], saved_v[tick], saved_s[tick] = fired, voltage, synapse
    return spikes, saved_v, saved_s


def contrast(spikes, arm):
    trial, control = spikes[:, arm], spikes[:, 1]
    delta = trial.sum(axis=0) - control.sum(axis=0)
    differing = trial != control
    matching_counts_different_times = (delta == 0) & differing.any(axis=0)
    first = np.argmax(differing, axis=0)
    return {
        "extra_count_phases": int((delta > 0).sum()),
        "lost_count_phases": int((delta < 0).sum()),
        "equal_count_changed_phase": int(matching_counts_different_times.sum()),
        "identical_phases": int((~differing.any(axis=0)).sum()),
        "first_differing_tick_range": [int(first[differing.any(axis=0)].min()),
                                       int(first[differing.any(axis=0)].max())] if differing.any() else None,
        "net_count_by_phase": delta.tolist(),
    }


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, require_sha

    validate_inputs(args.graph, args.pairs)
    require_sha(args.traces, TRACE_SHA, "archived full brain trace")
    require_sha(args.result, RESULT_SHA, "archived full brain result")
    result = json.loads(args.result.read_bytes())
    readouts, ticks = result["readouts"], result["clock_ticks"]
    with np.load(args.traces, allow_pickle=False) as trace:
        dn = readouts.index(VISUAL[0])
        events = [np.flatnonzero(trace[f"{arm}_spikes"][:, dn]) for arm in ARMS]
        if any(event.tolist() != result["arms"][arm]["dn_spike_ticks"] for arm, event in zip(ARMS, events)):
            raise ValueError("parent DN events disagree with trace")
        errors = {}
        for _, relay, count, _ in SMALL_RELAYS:
            col = readouts.index(relay)
            arrivals = np.column_stack([visual_arrivals(event, count, ticks) for event in events])
            spike, voltage, synapse = replay(arrivals, (), burn=0)
            expected = [np.column_stack([trace[f"{arm}_{field}"][:, col] for arm in ARMS])
                        for field in ("spikes", "point_voltage", "point_synapse")]
            if not np.array_equal(spike[:, :, 0], expected[0]):
                raise AssertionError(f"known relay {relay} spike mismatch")
            errors[str(relay)] = [float(np.max(np.abs(got[:, :, 0] - ref)))
                                  for got, ref in zip((voltage, synapse), expected[1:], strict=True)]
            if max(errors[str(relay)]) > 1e-11:
                raise AssertionError(f"known relay {relay} state mismatch")

    visual = np.column_stack([visual_arrivals(event, VISUAL[2], ticks) for event in events])
    cases = {}
    for label, setting, period, staggered in [
        ("rest", (), None, False),
        *((f"{source}_{period}_{phase}", contacts, period, phase == "staggered")
          for source, contacts in (("single", (BACKGROUND[0][2],)),
                                   ("six", tuple(edge[2] for edge in BACKGROUND)))
          for period in PERIODS for phase in (("aligned",) if source == "single" else ("aligned", "staggered"))),
    ]:
        spikes, voltage, _ = replay(visual, setting, period, staggered)
        cases[label] = {
            "background_period_ticks": period,
            "background_hz": 0. if period is None else 1000. / (period * DT_MS),
            "phases": spikes.shape[2],
            "spike_count_ranges": {name: [int(spikes[:, k].sum(0).min()), int(spikes[:, k].sum(0).max())]
                                   for k, name in enumerate(ARMS)},
            "peak_finished_voltage_mv": dict(zip(ARMS, voltage.max(axis=(0, 2)).tolist(), strict=True)),
            "positive_vs_positive_cut": contrast(spikes, 0),
            "negative_replay_vs_positive_cut": contrast(spikes, 2),
            "any_effect_both_signs_at_same_phase": int(
                ((spikes[:, 0] != spikes[:, 1]).any(axis=0) & (spikes[:, 2] != spikes[:, 1]).any(axis=0)).sum()),
        }
    if any(bounds != [0, 0] for bounds in cases["rest"]["spike_count_ranges"].values()):
        raise AssertionError("no-background sentinel should remain subthreshold under the recorded DN trains")
    control, _, _ = replay(np.zeros((1000, 1)), (181,), REFRACTORY, burn=0)
    if not control.any():
        raise AssertionError("threshold/reset path was not exercised by the maximum-rate sentinel")
    return {"scope": "offline ordinary INXXX023 single-cell replay with identical synthetic backgrounds",
            "graph_sha256": GRAPH_ID, "trace_sha256": TRACE_SHA, "result_sha256": RESULT_SHA,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "target_body": RELAY, "visual_edge": VISUAL, "background_edges": BACKGROUND,
            "dt_ms": DT_MS, "delay_ticks": DELAY, "refraction_ticks": REFRACTORY,
            "measured_ticks": ticks, "burn_in_ticks": BURN_IN, "cases": cases,
            "max_replay_errors_mv_and_trace": errors, "high_rate_sentinel_spikes": int(control.sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "pairs", "traces", "result", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")
