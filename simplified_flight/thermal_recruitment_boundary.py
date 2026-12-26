"""Bound first-spike recruitment on the first two thermal hops, using a saved full-graph trace."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.feather as feather


GRAPH = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
TRACE = "80c93a867f00c5fa7297927dd45b35e797c78a86dcbda399e54ffbc07e7e6a40"
THERMAL_RESULT = "a59acb07c552780267812d197d80d83fa122c28f70c8a6e1bc348a36c8404f66"
TRN_IDS = (339719, 555319, 360278126, 558712154)
COUNTS = dict(zip(TRN_IDS, (271, 405, 52, 120), strict=True))
RELAY_IDS = (10736, 13936, 47019)
PAIR_COUNTS = {13936: 36, 47019: 73}
A, B = math.exp(-.005), math.exp(-.02)
C = (A - B) / 3
UNIT, GAP, DELAY, REFRACTORY = .02, 7., 18, 22
MIN_ISI = REFRACTORY + 1


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Unexpected bytes for {path}")
    return path


def peak(contacts, spacing, n_spikes=None):
    """Exact peak from rest for bounded event count & lower ISI, or its infinite supremum."""
    # A gap wider than spacing can be closed by shifting one block toward the
    # single-pulse maximum. Independent inputs achieve the maximum in phase.
    phases = np.arange(1, spacing + 1 if n_spikes is None else 93)
    log_decay = np.array([-.005, -.02])
    factors = np.ones(2) if n_spikes is None else -np.expm1(log_decay * n_spikes * spacing)
    totals = factors / -np.expm1(log_decay * spacing)
    voltage = contacts * UNIT / 3 * (totals[0] * A**phases - totals[1] * B**phases)
    best = voltage.argmax()
    return {"spacing_ticks": spacing, "spikes_per_source": n_spikes, "phase": int(phases[best]),
            "peak_mv_above_rest": float(voltage[best]), "crosses_from_rest": bool(voltage[best] > GAP)}


def run_point(events):
    """Scalar instance of the pinned prepare, threshold, finish and reset recurrence."""
    voltage, trace, ready = 0., 0., 0
    prepared, fired = [], []
    for tick in range(len(events) + DELAY + 180):
        if tick >= ready:
            voltage = A * voltage + C * trace
            prepared.append(voltage)
            relative = tick - DELAY
            if voltage > GAP:
                fired.append(tick)
                voltage, trace, ready = 0., 0., tick + REFRACTORY
            else:
                trace = B * trace + (events[relative] if 0 <= relative < len(events) else 0.)
        else:
            prepared.append(voltage)
    return np.asarray(prepared), fired


def evidence(folder):
    result = json.loads(pinned(folder / "thermal_tibia_result.json", THERMAL_RESULT).read_text())
    columns = result["readouts"]
    source_columns = [columns.index(body) for body in TRN_IDS]
    target = columns.index(10736)
    with np.load(pinned(folder / "thermal_tibia_traces.npz", TRACE), allow_pickle=False) as trace:
        warm, sham = (np.concatenate((trace["common_25c_spikes"], trace[f"{case}_spikes"]))[:, source_columns]
                      for case in ("warm", "sham"))
        if np.any(warm.sum(axis=0) != 1) or np.any(sham) or not np.all(warm[755]):
            raise ValueError("Expected exactly the archived synchronous left VP2 volley")
        observed = trace["warm_point_voltage"][:, target] - trace["sham_point_voltage"][:, target]
    voltage, fired = run_point((warm @ np.asarray(list(COUNTS.values()))) * UNIT)
    expected = voltage[700:900]
    error = np.max(np.abs(expected - observed))
    if fired or len(observed) != 200 or error > 1e-10 or 700 + expected.argmax() != 865:
        raise AssertionError("The isolated first-hop waveform differs from the saved full-graph result")
    n = sum(COUNTS.values())
    four_train_conditions = [peak(n, r) for r in (541, 135, 130, 129)]
    finite = [peak(n, MIN_ISI, k) for k in (1, 2, 3)]
    controls = {}
    for k in (2, 3):
        events = np.zeros((k - 1) * 45 + 1)
        events[::45] = n * UNIT
        values, times = run_point(events)
        bound = peak(n, 45, k)
        if bool(times) != bound["crosses_from_rest"] or (k == 3 and times[0] != 139):
            raise AssertionError("Two/three-volley first-spike control differs")
        if k == 2 and not math.isclose(values.max(), bound["peak_mv_above_rest"], abs_tol=1e-12):
            raise AssertionError("Subthreshold control fails the voltage envelope")
        controls[str(k)] = {**bound, "spike_ticks": times, "prepared_peak_mv_above_rest": float(values.max())}
    return {"archived_peak_mv_above_rest": float(expected.max()), "archived_waveform_max_error_mv": float(error),
            "single_volley_weight_factor_for_threshold": GAP / expected.max(),
            "tonic_default_18_5_hz_to_each_left_body": four_train_conditions[0],
            "tonic_alternative_74_hz_to_each_left_body": four_train_conditions[1],
            "threshold_isi_bracket": four_train_conditions[2:], "finite_refractory_limited": finite,
            "diagnostic_volley_control": controls}


def inventory(graph, report):
    filenames = ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy", "nodes.feather")
    paths = [pinned(graph / name, report["graph_files"][name]["sha256"]) for name in filenames]
    ids, row, col, counts = (np.load(path, mmap_mode="r", allow_pickle=False) for path in paths[:4])
    labels = feather.read_table(paths[4], columns=["bodyId", "class", "type"]).to_pandas().set_index("bodyId")
    if (len(ids), len(col), len(row), len(counts)) != (167216, 25587572, 167217, 25587572) or not labels.index.is_unique:
        raise ValueError("Graph identity or shape differs")

    def incoming(body):
        index = int(np.searchsorted(ids, body))
        if index == len(ids) or ids[index] != body:
            raise ValueError(f"Graph is missing body {body}")
        return {int(ids[col[e]]): int(counts[e]) for e in range(int(row[index]), int(row[index + 1]))}

    def label(body):
        return {field: value if isinstance(value, str) else "" for field, value in labels.loc[body].items()}

    trn_ids = set(labels[labels.type.str.match(r"^TRN_VP[1-5](?:$|_)", na=False)].index)
    result = {}
    for body in RELAY_IDS:
        edges = incoming(body)
        expected = COUNTS if body == 10736 else {10736: PAIR_COUNTS[body]}
        if {source: edges[source] for source in expected} != expected:
            raise ValueError(f"Frozen thermal edge multiplicity differs at {body}")
        candidates = [{"body": pre, "contacts": n, **label(pre)} for pre, n in
                      sorted(edges.items(), key=lambda pair: (-pair[1], pair[0]))]
        two_hop = []
        for candidate in candidates:
            relay = candidate["body"]
            if relay in trn_ids or relay == body:
                continue
            sources = incoming(relay)
            overlap = sorted(set(sources) & trn_ids)
            if overlap:
                two_hop.append({"relay": candidate, "trn_inputs": [
                    {"body": source, "contacts": sources[source], **label(source)} for source in overlap]})
        result[str(body)] = {"identity": label(body), "incoming_pairs": len(edges), "incoming_contacts": sum(edges.values()),
                             "top12": candidates[:12],
                             "direct_trn_candidates": [candidate for candidate in candidates if candidate["body"] in trn_ids],
                             "via_one_relay_trn_candidates": two_hop}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-report", required=True, type=Path)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--thermal-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(pinned(args.graph_report, GRAPH).read_text())
    downstream = {str(body): {"contacts": count, "max_ordinary": peak(count, MIN_ISI),
                              "guard_22_ticks": peak(count, REFRACTORY)}
                  for body, count in PAIR_COUNTS.items()}
    value = {"schema": "mukha.thermal-recruitment-boundary.v1", "graph_sha256": GRAPH,
             "parent_result_sha256": THERMAL_RESULT, "parent_trace_sha256": TRACE,
             "source_sha256": sha(Path(__file__)),
             "scope": "isolated first spikes from rest at fixed gain; no background, other conductances or learning",
             "first_hop": evidence(args.thermal_output), "second_hop": downstream,
             "graph_inventory": inventory(args.graph_dir, report)}
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
