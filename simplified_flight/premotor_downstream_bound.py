"""Bound isolated routes from the active INXXX023 to the six cockpit motors."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .premotor_phase_check import A, B, CONTACT_WEIGHT, DT_MS, REFRACTORY, RELAY, REST, THRESHOLD


PARENT_RESULT = "19c8dd6d71e96b8bd3261b05954662d9bed0a04651a1853f5e97e0b8c0046774"
PARENT_TRACE = "45605fb0d801ef2427eb6fc35c29adc3bd2f2cf579174f9ab68ff1bbc011d1c6"
MOTORS = (804257, 815678, 810098, 821635, 827188, 1050031705)
OBSERVED_DOWNSTREAM = (800504, 800342, 31103, 906096)


def unit_upper_bound():
    # At most one event in each disjoint block of REFRACTORY possible ages.
    # After these blocks, (A**age - B**age)/3 is bounded by A**age/3.
    ages = np.arange(400 * REFRACTORY).reshape(-1, REFRACTORY)
    peaks = ((A ** ages - B ** ages) / 3).max(axis=1)
    tail = A ** ages.size / (3 * (1 - A ** REFRACTORY))
    return math.fsum(peaks) + tail


def analyze(graph, pairs, result, traces):
    from male_cns_artificial_profile_20261122 import APL, GRAPH_FILES, GRAPH_ID, PAIRS_SHA, require_sha

    for name, digest in GRAPH_FILES.items():
        require_sha(graph / name, digest, "MaleCNS graph")
    require_sha(pairs, PAIRS_SHA, "local contact partition")
    require_sha(result, PARENT_RESULT, "matched-context result")
    require_sha(traces, PARENT_TRACE, "matched-context trace")
    ids, row, col, counts = (np.load(graph / name, mmap_mode="r", allow_pickle=False) for name in GRAPH_FILES)
    with np.load(pairs, allow_pickle=False) as package:
        selected = set(package["edge_ids"].tolist())
    source = int(np.searchsorted(ids, RELAY))
    outgoing = np.flatnonzero(col == source)
    targets = np.searchsorted(row[1:], outgoing, side="right")
    if ids[source] != RELAY or len(targets) != len(set(targets)) or selected.intersection(outgoing):
        raise ValueError("isolated first-hop bound requires unique ordinary relay output edges")
    first_hop = dict(zip(map(int, targets), map(int, outgoing), strict=True))
    bound = CONTACT_WEIGHT * unit_upper_bound()

    paths, motor_limits = {}, {}
    for body in MOTORS:
        post = int(np.searchsorted(ids, body))
        if ids[post] != body or post in first_hop:
            raise ValueError("unexpected direct relay to cockpit motor")
        intermediates = []
        for second in range(int(row[post]), int(row[post + 1])):
            middle = int(col[second])
            if middle in first_hop:
                if middle in APL or second in selected:
                    raise ValueError("two-hop bound requires ordinary point transmission")
                first = first_hop[middle]
                intermediates.append({"intermediate_body": int(ids[middle]), "edges": [first, second],
                                      "contacts": [int(counts[first]), int(counts[second])],
                                      "first_hop_upper_mv": bound * int(counts[first])})
        paths[str(body)] = intermediates
        # Deliberately allow all intermediate sources to spike independently,
        # even when the isolated first hop is insufficient to recruit them.
        motor_limits[str(body)] = bound * sum(edge["contacts"][1] for edge in intermediates)

    readouts = json.loads(result.read_bytes())["readouts"]
    observed = {}
    with np.load(traces, allow_pickle=False) as trace:
        for sign in ("positive", "negative"):
            volt = trace[f"{sign}_point_voltage"]
            cut = trace[f"{sign}_cut_point_voltage"]
            physical = trace[f"{sign}_physical"]
            events = trace[f"{sign}_spikes"][:, readouts.index(RELAY)]
            control = trace[f"{sign}_cut_spikes"][:, readouts.index(RELAY)]
            observed[sign] = {
                "relay_event_ticks": np.flatnonzero(events).tolist(),
                "cut_relay_event_ticks": np.flatnonzero(control).tolist(),
                "equal_physical_samples": physical.tobytes() == trace[f"{sign}_cut_physical"].tobytes(),
                "max_voltage_difference_mv": {str(body): float(np.max(np.abs(volt[:, readouts.index(body)]
                                                                             - cut[:, readouts.index(body)])))
                                              for body in (*OBSERVED_DOWNSTREAM, *MOTORS)},
            }
    return {"graph_sha256": GRAPH_ID, "matched_result_sha256": PARENT_RESULT, "trace_sha256": PARENT_TRACE,
            "scope": "ordinary point model, isolated first arrival at a resting intermediate, no other inputs",
            "source_body": RELAY, "dt_ms": DT_MS, "minimum_interspike_ticks": REFRACTORY,
            "point_threshold_above_rest_mv": THRESHOLD - REST, "per_contact_upper_mv": bound,
            "direct_contacts_to_cockpit_motors": 0, "two_hop_paths": paths,
            "motor_upper_mv_with_independently_maximal_intermediates": motor_limits,
            "any_isolated_first_hop_can_reach_threshold": any(
                edge["first_hop_upper_mv"] >= THRESHOLD - REST for edges in paths.values() for edge in edges),
            "recorded_full_graph_observations": observed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "pairs", "result", "traces", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    value = analyze(args.graph, args.pairs, args.result, args.traces)
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
