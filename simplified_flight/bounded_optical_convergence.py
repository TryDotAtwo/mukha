"""Bound ordinary point transmission from six optical relays under a fixed input cap."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .descending_point_closure import GRAPH_ID, PointGraph


RELAYS = (11117, 40829, 11696, 12973, 11077, 64618)
GAP_MV = 7.
EQUILIBRIUM_CAP_MV = 10.935
REFRACTORY_TICKS = 22
SPACING_TICKS = 200


def run(graph_dir, pairs):
    graph = PointGraph(graph_dir, pairs, check_descending_annotations=False)
    relays = np.asarray([graph.index(body) for body in RELAYS])
    counts = np.zeros(len(graph.ids), dtype=np.int64)
    graph.arrivals(relays, True, counts, set())
    # At this spacing the isolated EPSP has already peaked when the previous
    # spike arrives. Each older term is maximal at the shortest allowed gap.
    phase = np.arange(1, SPACING_TICKS + 1) / 10
    period = SPACING_TICKS / 10
    slow = np.exp(-phase / 20) / (-math.expm1(-period / 20))
    fast = np.exp(-phase / 5) / (-math.expm1(-period / 5))
    mv_per_contact = float(.02 / 3 * (slow - fast).max())
    mutual = int(counts[relays].max())
    # Consider the earliest short ISI in any relay. Before it, all prior
    # mutual spikes satisfy the spacing bound and each arrival is <= unit release.
    recovery_ms = (SPACING_TICKS - REFRACTORY_TICKS) / 10
    max_recovery = EQUILIBRIUM_CAP_MV * (-math.expm1(-recovery_ms / 20))
    earliest_short_gap_mv = max_recovery + mutual * mv_per_contact
    if earliest_short_gap_mv >= GAP_MV:
        raise ValueError("The claimed spacing cannot be proved from this capped input")
    counts[relays] = 0
    strongest = np.argsort(-counts, kind="stable")[:8]
    return {
        "scope": "Six point relays with capped optical voltage increments and their mutual ordinary "
                 "inputs, all other cells initially at rest; no other external or APL drive, no tonic "
                 "bias or modified CPG weights. All counted contacts are excitatory and release <= 1.",
        "graph_sha256": GRAPH_ID, "relays": RELAYS, "optical_equilibrium_cap_mv": EQUILIBRIUM_CAP_MV,
        "largest_mutual_input_contacts": mutual, "proved_minimum_spacing_ticks": SPACING_TICKS,
        "peak_if_spike_before_minimum_spacing_mv": earliest_short_gap_mv,
        "peak_mv_per_contact": mv_per_contact,
        "largest_nonrelay_targets": [{"body": int(graph.ids[i]), "contacts": int(counts[i]),
                                       "peak_mv": float(counts[i] * mv_per_contact)} for i in strongest],
        "first_nonrelay_spike_excluded": bool(counts.max() * mv_per_contact < GAP_MV),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph_dir, args.pairs)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
