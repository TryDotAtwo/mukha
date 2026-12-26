"""Measure feed-forward reach and a recurrent BRK motor corridor on the fixed profile.

The envelope is for a quiescent circuit with input only at the exact listed
sources. It uses no measured firing schedule. Each input to a modeled
ordinary cell has minimum spacing 22 ticks, so its synaptic contribution
is at most its jump / (1 - exp(-2.2 ms / 5 ms)). Positive membrane filtering
cannot exceed that bound and reset/refractory cannot increase it. The
recurrent closure admits any next cell whose inputs could exceed threshold
under that generous envelope; admission alone proves no spike will occur.

The separate replay imposes maximal synchronous admissible source trains.
It is a stress test of the current computational parameters. Source trains
here are neither calibrated from the BRK optogenetic dose nor recorded.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from remote_work.hige_order_20261106.male_cns_artificial_profile_20261122 import (
    APL, GRAPH_FILES, GRAPH_ID, PAIRS_SHA, require_sha,
)

BRK = (14113, 14973, 16542, 17510, 14863, 523843)
AFFERENTS = (817697, 821306, 908487, 912317)
MOTORS = (815344, 800636)
SOURCES = (*BRK, *AFFERENTS)
GROUPS = {"sham": (), "proprioception_only": AFFERENTS, "brk_only": BRK, "combined": SOURCES}

# Ordinary point-cell parameters from the fixed resident profile.
STEP_MS = 0.1
DELAY = 18
REFRACTORY = 22
REST = -52.0
THRESHOLD = -45.0
TAU_MEMBRANE = 20.0
TAU_SYNAPSE = 5.0
CONTACT_UNIT = 0.02
MAX_CONTACT_RESPONSE = CONTACT_UNIT / -math.expm1(-REFRACTORY * STEP_MS / TAU_SYNAPSE)
THRESHOLD_GAP = THRESHOLD - REST


def read_corridor(graph_dir, selected_pairs):
    for name, digest in GRAPH_FILES.items():
        require_sha(graph_dir / name, digest, "graph")
    require_sha(selected_pairs, PAIRS_SHA, "selected contacts")
    ids, row, col, counts = (
        np.load(graph_dir / name, mmap_mode="r", allow_pickle=False) for name in GRAPH_FILES
    )
    compact = {body: int(np.flatnonzero(ids == body).item()) for body in (*SOURCES, *MOTORS)}
    source_set = set(compact[body] for body in SOURCES)
    motors = [compact[body] for body in MOTORS]
    excluded = {*source_set, *map(int, APL), 2403}
    premotor = set(map(int, np.concatenate([col[row[cell]:row[cell + 1]] for cell in motors])))
    relays = [cell for cell in premotor - excluded - set(motors)
              if any(int(presynaptic) in source_set for presynaptic in col[row[cell]:row[cell + 1]])]
    neighborhood = np.array([*(compact[body] for body in SOURCES), *motors, *sorted(relays)])
    columns = {int(node): i for i, node in enumerate(neighborhood)}
    rows, cols, weights, edges = [], [], [], []
    for cell in neighborhood[len(SOURCES):]:
        for edge in range(int(row[cell]), int(row[cell + 1])):
            before = int(col[edge])
            if before in columns:
                rows.append(columns[int(cell)])
                cols.append(columns[before])
                weights.append(int(counts[edge]))
                edges.append(edge)
    with np.load(selected_pairs, allow_pickle=False) as pairs:
        if np.intersect1d(edges, pairs["edge_ids"]).size:
            raise ValueError("corridor includes a modeled plastic pair")
    contacts = csr_matrix((weights, (rows, cols)), shape=(len(neighborhood), len(neighborhood)))
    if np.any(contacts.data <= 0):
        raise ValueError("corridor includes a nonpositive contact count")
    return ids[neighborhood], contacts


def envelopes(bodies, contacts, sources):
    source_mask = np.isin(bodies, sources)
    source_contacts = contacts @ source_mask
    can_fire_first = source_contacts * MAX_CONTACT_RESPONSE > THRESHOLD_GAP
    can_fire_first[:len(SOURCES) + len(MOTORS)] = False
    first_relay_contacts = contacts @ can_fire_first
    reachable = source_mask.copy()
    front_sizes = []
    first_possible_tick = dict.fromkeys(MOTORS)
    earliest = 1
    while True:
        admitted = (contacts @ reachable) * MAX_CONTACT_RESPONSE > THRESHOLD_GAP
        newcomers = admitted & ~reachable
        if not newcomers.any():
            break
        earliest += DELAY + 1
        for body, present in zip(bodies, newcomers, strict=True):
            if present and int(body) in first_possible_tick:
                first_possible_tick[int(body)] = earliest
        front_sizes.append(int(np.count_nonzero(newcomers)))
        reachable |= newcomers
    return {
        "isolated_two_hop": {
            str(body): {
                "direct_source_contacts": int(source_contacts[index]),
                "relay_contacts_from_cells_which_could_fire": int(first_relay_contacts[index]),
                "depolarization_upper_mv": float(
                    (source_contacts[index] + first_relay_contacts[index]) * MAX_CONTACT_RESPONSE
                ),
                "admitted_relays": bodies[contacts.getrow(index).indices[
                    can_fire_first[contacts.getrow(index).indices]
                ]].tolist(),
            } for index, body in enumerate(bodies[len(SOURCES):len(SOURCES) + len(MOTORS)], len(SOURCES))
        },
        "recurrent_possible_front_sizes": front_sizes,
        "recurrent_motor_first_possible_tick_lower_bound": first_possible_tick,
    }


def replay(bodies, contacts, sources, *, cut_direct_afferents=False):
    source_mask = np.isin(bodies, sources)
    weights = contacts.astype(np.float64) * CONTACT_UNIT
    if cut_direct_afferents:
        coo = weights.tocoo()
        retained = ~(np.isin(bodies[coo.row], MOTORS) & np.isin(bodies[coo.col], AFFERENTS))
        weights = csr_matrix((coo.data[retained], (coo.row[retained], coo.col[retained])), shape=weights.shape)
    modeled = ~np.isin(bodies, SOURCES)
    voltage = np.full(len(bodies), REST)
    synapse = np.zeros_like(voltage)
    ready = np.zeros(len(bodies), dtype=np.int64)
    slots = DELAY + 1
    ring = np.zeros((slots, len(bodies)), dtype=bool)
    a = math.exp(-STEP_MS / TAU_MEMBRANE)
    b = math.exp(-STEP_MS / TAU_SYNAPSE)
    c = (a - b) * TAU_SYNAPSE / (TAU_MEMBRANE - TAU_SYNAPSE)
    ticks = (300, 16000)
    first_spike = np.full(len(bodies), -1, dtype=np.int64)
    spike_counts = np.zeros(len(bodies), dtype=np.int64)
    peak_voltage = voltage.copy()
    first_synaptic_input = np.full(len(bodies), -1, dtype=np.int64)
    first_depolarization = first_synaptic_input.copy()
    out = {}
    for tick in range(ticks[-1]):
        arrivals = weights @ ring[(tick - DELAY) % slots]
        allowed = modeled & (tick >= ready)
        voltage[allowed] = REST + a * (voltage[allowed] - REST) + c * synapse[allowed]
        synapse[allowed] = b * synapse[allowed] + arrivals[allowed]
        np.maximum(peak_voltage, voltage, out=peak_voltage)
        first_synaptic_input[allowed & (arrivals > 0) & (first_synaptic_input < 0)] = tick
        first_depolarization[(voltage > REST) & (first_depolarization < 0)] = tick
        emitted = allowed & (voltage > THRESHOLD)
        voltage[emitted] = REST
        synapse[emitted] = 0.0
        ready[emitted] = tick + REFRACTORY
        if tick >= 1 and (tick - 1) % REFRACTORY == 0:
            emitted |= source_mask
        ring[tick % slots] = emitted
        first_spike[emitted & (first_spike < 0)] = tick
        spike_counts += emitted
        if tick + 1 in ticks:
            out[tick + 1] = {
                "motors": {
                    str(body): {"spikes": int(spike_counts[i]), "first_spike_tick": int(first_spike[i]),
                                "first_synaptic_input_tick": int(first_synaptic_input[i]),
                                "first_depolarization_tick": int(first_depolarization[i]),
                                "peak_before_reset_mv": float(peak_voltage[i])}
                    for i, body in enumerate(bodies) if body in MOTORS
                },
                "modeled_spiking_cells": int(np.count_nonzero((spike_counts > 0) & modeled)),
            }
    out["modeled_first_spikes"] = {int(body): int(tick) for body, tick in zip(bodies[modeled], first_spike[modeled])
                                   if tick >= 0}
    return out


def analyze(graph_dir, pairs):
    bodies, contacts = read_corridor(graph_dir, pairs)
    bounds = {name: envelopes(bodies, contacts, source) for name, source in GROUPS.items()}
    replays = {name: replay(bodies, contacts, source) for name, source in GROUPS.items()}
    replays["combined_cut_direct_proprioceptors_to_motors"] = replay(
        bodies, contacts, SOURCES, cut_direct_afferents=True,
    )
    if replays["sham"][16000]["modeled_spiking_cells"]:
        raise RuntimeError("quiet model emitted in sham")
    for name, comparison in bounds.items():
        possible = comparison["recurrent_motor_first_possible_tick_lower_bound"]
        for body in MOTORS:
            observed = replays[name][16000]["motors"][str(body)]["first_spike_tick"]
            if observed >= 0 and (possible[body] is None or observed < possible[body]):
                raise RuntimeError("replay violated conservative recruitment bound")
    return {
        "scope": "selected_artificial_point_circuit_from_rest",
        "graph_sha256": GRAPH_ID, "selected_pairs_sha256": PAIRS_SHA,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "brk_body_ids": BRK, "proprioceptor_candidate_body_ids": AFFERENTS, "motor_body_ids": MOTORS,
        "recurrent_bodies_after_source_slots": bodies[len(SOURCES):].tolist(), "contact_edges": int(contacts.nnz),
        "max_contact_response_mv": MAX_CONTACT_RESPONSE, "threshold_gap_mv": THRESHOLD_GAP,
        "stimulus": "simultaneous imposed source spikes at ticks 1+22k; matched initial rest",
        "bounds": bounds, "replay": replays,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--selected-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.graph_dir, args.selected_pairs)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")
