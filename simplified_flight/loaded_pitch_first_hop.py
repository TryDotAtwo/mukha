"""Replay isolated ordinary inputs using DN and knee-afferent events from the loaded probe."""

import argparse
import json
from pathlib import Path

import numpy as np

from .premotor_phase_check import A, B, C, CONTACT_WEIGHT, DELAY, REST, THRESHOLD
from remote_work.hige_order_20261106.male_cns_candidate_bundle_20261122.male_cns_artificial_profile_20261122 import (
    APL, GRAPH_FILES, GRAPH_ID, MAPPING_SHA, PAIRS_SHA, file_sha, require_sha,
)


SOURCES = (11872, 913052)


def run(graph, pairs, mapping, result_path, traces_path):
    result = json.loads(result_path.read_bytes())
    if result["graph_sha256"] != GRAPH_ID:
        raise ValueError("loaded probe used a different graph")
    require_sha(traces_path, result["traces_sha256"], "loaded probe traces")
    for name, digest in GRAPH_FILES.items():
        require_sha(graph / name, digest, "MaleCNS graph")
    require_sha(pairs, PAIRS_SHA, "local selection")
    require_sha(mapping, MAPPING_SHA, "APL mapping")
    ids, rows, cols, counts = (np.load(graph / name, mmap_mode="r", allow_pickle=False) for name in GRAPH_FILES)
    source_idx = np.searchsorted(ids, SOURCES)
    if not np.array_equal(ids[source_idx], SOURCES):
        raise ValueError("source identities differ")
    with np.load(pairs, allow_pickle=False) as pair_data, np.load(mapping, allow_pickle=False) as apl_data:
        other_edges = np.union1d(pair_data["edge_ids"], apl_data["edge_id"])
    direct = []
    for source in source_idx:
        edges = np.flatnonzero(cols == source)
        targets = np.searchsorted(rows[1:], edges, side="right")
        keep = ~np.isin(edges, other_edges) & ~np.isin(targets, [*APL, *source_idx, 2403])
        direct.append((targets[keep], counts[edges[keep]]))
    targets = np.union1d(*[target for target, _ in direct])
    weights = np.zeros((len(SOURCES), len(targets)))
    for index, (post, contacts) in enumerate(direct):
        weights[index, np.searchsorted(targets, post)] = CONTACT_WEIGHT * contacts
    clocks = {}
    observed_nodes = np.asarray(result["readouts"], dtype=ids.dtype)
    trace_columns = [result["readouts"].index(node) for node in SOURCES]
    matched = np.intersect1d(observed_nodes, ids[targets])

    with np.load(traces_path, allow_pickle=False) as data:
        for tilt in (-12, 12):
            arm_prediction = {}
            for arm in ("moving", "vision_cut", "stationary"):
                prefix = f"{tilt}_{arm}"
                events = data[f"{prefix}_spikes"][:, trace_columns]
                force = data[f"{prefix}_force"][:, int(tilt > 0)]
                voltage = data[f"{prefix}_point_voltage"]
                arrivals = np.zeros((len(events), len(targets)))
                arrivals[DELAY:] = events[:-DELAY].astype(float) @ weights
                synapse, v = np.zeros(len(targets)), np.full(len(targets), REST)
                trace = np.empty_like(arrivals)
                for tick, arrival in enumerate(arrivals):
                    v = REST + A * (v - REST) + C * synapse
                    if np.any(v > THRESHOLD):
                        raise RuntimeError("a resting recipient reached threshold in the first-hop replay")
                    trace[tick] = v
                    synapse = B * synapse + arrival
                arm_prediction[arm] = trace
                peak_tick, peak_target = np.unravel_index(trace.argmax(), trace.shape)
                delta = np.abs(trace - REST) > 1e-10
                response_with_contact = np.flatnonzero(delta.any(axis=1) & (force > 1e-12))
                clocks[prefix] = {
                    "source_spike_ticks": {str(node): np.flatnonzero(spikes).tolist()
                                           for node, spikes in zip(SOURCES, events.T, strict=True)},
                    "recipient_peak": {"body": int(ids[targets[peak_target]]), "tick": int(peak_tick),
                                       "voltage_mv": float(trace[peak_tick, peak_target]),
                                       "threshold_headroom_mv": float(THRESHOLD - trace[peak_tick, peak_target])},
                    "first_predicted_response_with_original_face_loaded": (
                        int(response_with_contact[0]) if len(response_with_contact) else None),
                    "observed_vs_isolated_max_error_mv": {
                        str(node): float(np.max(np.abs(
                            trace[:, np.searchsorted(ids[targets], node)] - voltage[:, np.flatnonzero(
                                observed_nodes == node)[0]])))
                        for node in matched},
                }
            difference = arm_prediction["moving"] - arm_prediction["vision_cut"]
            tick, recipient = np.unravel_index(np.abs(difference).argmax(), difference.shape)
            clocks[f"{tilt}_isolated_visual_contrast"] = {
                "largest_absolute_difference_body": int(ids[targets[recipient]]), "tick": int(tick),
                "moving_minus_cut_mv": float(difference[tick, recipient]),
            }
    return {"scope": "First-hop replay from rest of the two recorded sources. APL, local and source recipients "
                     "are excluded. Other synaptic inputs are absent from this calculation.",
            "graph_sha256": GRAPH_ID, "loaded_result_sha256": file_sha(result_path),
            "loaded_traces_sha256": result["traces_sha256"],
            "ordinary_point_recipient_count": len(targets), "runs": clocks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "pairs", "mapping", "result", "traces", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.graph, args.pairs, args.mapping, args.result, args.traces)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
