"""Bound ordinary point-path recruitment from bilateral DNp07 into pitch motors."""

import argparse
import json
from pathlib import Path

import numpy as np

from .resident_pilot import MOTOR_BODIES
from .thermal_recruitment_boundary import GAP, REFRACTORY, peak, pinned, sha


GRAPH = "b30e21078c0479ac288e7f9d3b7cb2c9eb76aa3b9707f3a2b9fa6a92bb822ef3"
DNP07 = (11513, 11704)  # Right and left.


def analyse(graph):
    manifest = json.loads(pinned(graph / "manifest.json", GRAPH).read_bytes())
    names = ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy")
    ids, rows, columns, counts = (
        np.load(pinned(graph / name, manifest["files"][name]["sha256"]), mmap_mode="r", allow_pickle=False)
        for name in names
    )

    def idx(body):
        index = int(np.searchsorted(ids, body))
        if index == len(ids) or ids[index] != body:
            raise ValueError(f"Missing MaleCNS body {body}")
        return index

    source_indices = tuple(map(idx, DNP07))
    fanout = []
    initial_contacts = np.zeros(len(ids), dtype=np.int64)
    for source in source_indices:
        edges = np.flatnonzero(columns == source)
        targets = np.searchsorted(rows, edges, side="right") - 1
        np.add.at(initial_contacts, targets, counts[edges])
        fanout.append(len(edges))

    maximum = int(initial_contacts.max())
    strongest_target = int(ids[initial_contacts.argmax()])
    if (sum(fanout), int(np.count_nonzero(initial_contacts)), strongest_target, maximum) != (
        1579, 1230, 16616, 212
    ):
        raise ValueError("Pinned DNp07 contact census differs")

    may_spike_as_one_hop = initial_contacts * peak(1, REFRACTORY)["peak_mv_above_rest"] > GAP
    may_spike_as_one_hop[list(source_indices)] = False
    motors = {}
    for body in MOTOR_BODIES:
        target = idx(body)
        edge_ids = np.arange(rows[target], rows[target + 1], dtype=np.int64)
        predecessors = columns[edge_ids]
        relay_edges = edge_ids[may_spike_as_one_hop[predecessors] & (predecessors != target)]
        direct = int(initial_contacts[target])
        relays = [
            {"body": int(ids[columns[e]]), "edge": int(e), "dn_contacts": int(initial_contacts[columns[e]]),
             "motor_contacts": int(counts[e])}
            for e in relay_edges
        ]
        combined = direct + sum(relay["motor_contacts"] for relay in relays)
        motors[str(body)] = {"direct_contacts": direct, "potentially_active_relays": relays,
                             "combined_voltage_bound": peak(combined, REFRACTORY)}

    regular_bounds = {
        str(spacing): peak(maximum, spacing)
        for spacing in (108, 66, 47, REFRACTORY)
    }
    return {
        "scope": "isolated ordinary point paths from rest, +0.02 per contact, at most one intermediate spiking relay",
        "graph_manifest_sha256": GRAPH, "source_sha256": sha(Path(__file__)),
        "source_bodies": DNP07, "source_fanout": fanout,
        "union_targets": int(np.count_nonzero(initial_contacts)),
        "strongest_target": strongest_target, "max_combined_contacts": maximum,
        "strongest_target_bounds_by_min_spacing": regular_bounds,
        "possible_first_relays_at_22_ticks": [
            {"body": int(ids[i]), "dn_contacts": int(initial_contacts[i])}
            for i in np.flatnonzero(may_spike_as_one_hop)
        ],
        "motors": motors,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("graph", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = analyse(args.graph)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
