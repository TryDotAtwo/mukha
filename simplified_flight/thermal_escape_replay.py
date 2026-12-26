"""Replay the pinned left VP2-to-DNp06 point chain from saved thermal spikes."""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np


GRAPH = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
GRAPH_MANIFEST = "b30e21078c0479ac288e7f9d3b7cb2c9eb76aa3b9707f3a2b9fa6a92bb822ef3"
PAIR_FILE = "6c44c2afb80f581afe6b4f36dbf6cc6fe34a70fdff983ec097ef41c0548713e0"
RECEIPT = "dd2bfd0e77bc141073bac2f0c8f8983cc6d2ee548fb8057974ef135ff942d966"
SOURCES = (339719, 555319, 360278126, 558712154)
NODES = {10736: "VP2_adPN", 13936: "LHPV2g1", 47019: "LHPV2g1", 555383: "PVLP076", 10228: "DNp06"}
# Incoming MaleCNS CSR, tuple = (pre body, post body, contacts, zero-based edge index).
# These rows do not intersect the selected-contact mask. None touches an APL.
LEFT_EDGES = (
    (339719, 10736, 271, 833827),
    (555319, 10736, 405, 833874),
    (360278126, 10736, 52, 833882),
    (558712154, 10736, 120, 833883),
    (10736, 13936, 36, 2661549),
    (10736, 47019, 73, 9828472),
    (13936, 555383, 88, 21984789),
    (47019, 555383, 49, 21985307),
    (555383, 10228, 279, 321542),
)
RIGHT_EDGES = (
    (70171, 10175, 11, 262459),
    (514687, 10175, 2, 262941),
    (514688, 10175, 5, 262942),
    (10175, 16084, 2, 3434869),
    (10175, 16264, 1, 3495195),
    (70171, 11521, 4, 1418961),
    (514687, 11521, 10, 1419010),
    (514688, 11521, 4, 1419011),
    (11521, 16264, 1, 3495229),
    (16084, 10867, 71, 936720),
    (16264, 10867, 91, 936730),
    (10867, 10584, 281, 708865),
)

DT_MS, TAU_M_MS, TAU_S_MS = .1, 20., 5.
DELAY, REFRACTORY = 18, 22
REST = RESET = -52.
THRESHOLD, PER_CONTACT = -45., .02
A, B = math.exp(-DT_MS / TAU_M_MS), math.exp(-DT_MS / TAU_S_MS)
C = (A - B) * TAU_S_MS / (TAU_M_MS - TAU_S_MS)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"thermal replay input differs: {path.name}")
    return raw


def read_saved(folder):
    receipt = json.loads(read_pinned(folder / "thermal_worker_result.json", RECEIPT))
    result = json.loads(read_pinned(folder / "thermal_result.json", receipt["result_sha256"]))
    if (receipt["exit_code"] != 0 or receipt["pairs_sha256"] != PAIR_FILE or result["backend"] != "cpu"
            or result["graph_sha256"] != GRAPH or result["induction"] is not False):
        raise ValueError("unexpected thermal result scope")
    raw = read_pinned(folder / "thermal_traces.npz", result["trace_sha256"])
    keys = ("common_25c", "sham", "warm", "cool")
    columns = result["readout_body_ids_in_order"]
    indices = [columns.index(body) for body in SOURCES]
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        fields = ("spikes", "point_voltage", "point_synapse", "physical")
        if any((a := archive[f"sham_{field}"]).dtype != (b := archive[f"sham_repeat_{field}"]).dtype
               or a.shape != b.shape or a.tobytes() != b.tobytes() for field in fields):
            raise ValueError("archived sham repeat differs")
        spikes = {key: archive[f"{key}_spikes"][:, indices] for key in keys}
    start = result["probe_start_tick"]
    if (len(spikes["common_25c"]) != start
            or any(len(spikes[key]) != len(spikes["sham"]) for key in keys[1:])
            or any(value.dtype != np.uint8 or np.any(value > 1) for value in spikes.values())):
        raise ValueError("archived source spikes disagree with timing or type")
    return receipt, result, spikes


def replay(source_spikes):
    """Advance ordinary finish, threshold and reset phases on the pruned circuit."""
    bodies = (*SOURCES, *NODES)
    index = {body: i for i, body in enumerate(bodies)}
    edge_indices = [(index[pre], index[post] - len(SOURCES), count * PER_CONTACT)
                    for pre, post, count, _ in LEFT_EDGES]
    shape = (len(source_spikes), len(NODES))
    emitted = np.zeros((shape[0], len(bodies)), np.uint8)
    emitted[:, :len(SOURCES)] = source_spikes
    arrival = np.zeros(shape)
    prepared = np.empty(shape)
    finish_synapse = np.empty(shape)
    blocked = np.empty(shape, dtype=bool)
    voltage = np.full(len(NODES), REST)
    synapse = np.zeros(len(NODES))
    ready = np.zeros(len(NODES), np.int64)
    for tick in range(shape[0]):
        active = tick >= ready
        if tick >= DELAY:
            for pre, post, weight in edge_indices:
                arrival[tick, post] += weight * emitted[tick - DELAY, pre]
        voltage[active] = REST + A * (voltage[active] - REST) + C * synapse[active]
        prepared[tick] = voltage
        fired = active & (voltage > THRESHOLD)
        blocked[tick] = ~active
        synapse[active] = B * synapse[active] + arrival[tick, active]
        voltage[fired], synapse[fired], ready[fired] = RESET, 0., tick + REFRACTORY
        finish_synapse[tick] = synapse
        emitted[tick, len(SOURCES):] = fired
    return {"spikes": emitted[:, len(SOURCES):], "arrival": arrival, "prepared": prepared,
            "finish_synapse": finish_synapse, "blocked": blocked}


def first(mask, start=0):
    active = np.flatnonzero(mask)
    return int(active[0]) + start if len(active) else None


def summarize(run, start, reference):
    result = {}
    for i, (body, label) in enumerate(NODES.items()):
        voltage = run["prepared"][start:, i]
        peak = int(voltage.argmax())
        arrival = run["arrival"][start:, i]
        result[str(body)] = {
            "type": label,
            "first_arrival_tick": first(arrival > 0, start),
            "first_finished_trace_difference_vs_sham_tick": first(
                run["finish_synapse"][start:, i] != reference["finish_synapse"][start:, i], start
            ),
            "first_prepared_voltage_difference_vs_sham_tick": first(
                abs(voltage - reference["prepared"][start:, i]) > 1e-10, start
            ),
            "peak_prepared_mv": float(voltage[peak]),
            "peak_prepared_tick": start + peak,
            "threshold_minus_peak_mv": float(THRESHOLD - voltage[peak]),
            "common_spikes": int(run["spikes"][:start, i].sum()),
            "probe_spikes": int(run["spikes"][start:, i].sum()),
            "first_probe_spike_tick": first(run["spikes"][start:, i], start),
            "arrival_ticks_blocked_by_refractory": int(np.count_nonzero(
                (arrival > 0) & run["blocked"][start:, i]
            )),
        }
    return result


def run(folder):
    receipt, result, spikes = read_saved(folder)
    start = result["probe_start_tick"]
    histories = {key: replay(np.concatenate((spikes["common_25c"], spikes[key])))
                 for key in ("sham", "cool", "warm")}
    rows = {}
    for key, values in histories.items():
        rows[key] = {
            "temperature_c": result["cases"][key]["temperature_c"],
            "source_common_spikes": spikes["common_25c"].sum(axis=0).tolist(),
            "source_probe_spikes": spikes[key].sum(axis=0).tolist(),
            "first_source_probe_difference_vs_sham_tick": first((spikes[key] != spikes["sham"]).any(axis=1), start),
            "nodes": summarize(values, start, histories["sham"]),
        }
    return {
        "scope": "pruned_left_thermal_escape_point_chain_with_archived_source_events",
        "graph_sha256": GRAPH, "graph_export_manifest_sha256": GRAPH_MANIFEST,
        "selected_pairs_sha256": PAIR_FILE, "parent_receipt_sha256": RECEIPT,
        "parent_result_sha256": receipt["result_sha256"], "parent_trace_sha256": result["trace_sha256"],
        "parent_point_reference_sha256": receipt["files"]["apl_combined_cpu_reference_20261122.py"],
        "parent_profile_sha256": receipt["files"]["male_cns_artificial_profile_20261122.py"],
        "replay_source_sha256": sha(Path(__file__).read_bytes()),
        "dt_ms": DT_MS, "tau_membrane_ms": TAU_M_MS, "tau_trace_ms": TAU_S_MS,
        "ordinary_delay_ticks": DELAY, "refractory_ticks": REFRACTORY,
        "contact_unit": PER_CONTACT, "rest_mv": REST, "reset_mv": RESET, "strict_threshold_mv": THRESHOLD,
        "probe_start_tick": start, "probe_end_tick_exclusive": start + len(spikes["sham"]),
        "pinned_left_source_ids_in_order": SOURCES, "left_edges": LEFT_EDGES,
        "right_same_type_route_edges_anatomy_only": RIGHT_EDGES, "branches": rows,
        "scope_limit": "Only the listed nine left ordinary pairs carry events. Full-network state and synaptic inputs "
                       "at the five relay nodes were not recorded. The simulated common prefix starts these nodes at "
                       "rest and preserves their synthetic state and pending arrivals into the probe. This cannot "
                       "establish the full-network voltage, hot transients, or a pathway to PPL101 or learned control.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_output", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.parent_output), indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
