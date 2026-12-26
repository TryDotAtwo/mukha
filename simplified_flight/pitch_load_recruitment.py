"""Bound the first spikes possible with all annotated front-leg load afferents."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .premotor_phase_check import A, B, CONTACT_WEIGHT, DELAY, REFRACTORY, REST, THRESHOLD
from .descending_point_closure import MOTORS, SENSORY
from remote_work.hige_order_20261106.male_cns_candidate_bundle_20261122.male_cns_artificial_profile_20261122 import (
    APL, GRAPH_FILES, GRAPH_ID, MAPPING_SHA, PAIRS_SHA, file_sha, require_sha,
)


ANNOTATION_SHA = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"
LOADED_RESULT_SHA = "be1f7a727d087a81b8416ed7cba90fd8e1fbff10f59933fbc37fb8cbef85a0bf"
LOAD = {"L": (899926, 1061030026), "R": (877244, 1078099767)}
RECORDED = (11872, 913052)
RELAYS = (902476, 800549, 802951, 815344)
SOURCES = (*LOAD["L"], *LOAD["R"], *RECORDED)
ARMS = ("moving", "vision_cut", "stationary")


def write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def export(annotations, output):
    import pyarrow.compute as pc
    import pyarrow.feather as feather

    require_sha(annotations, ANNOTATION_SHA, "official MaleCNS v1 body annotations")
    table = feather.read_table(annotations, columns=("bodyId", "type", "subclass", "entryNerve", "rootSide"))
    cohort = table.filter(pc.and_(pc.equal(table["subclass"], "campaniform sensilla"),
                                  pc.equal(table["entryNerve"], "ProLN")))
    data = {"sha256": ANNOTATION_SHA, "rows": cohort.to_pylist()}
    validate_projection(data)
    write(output, data)


def validate_projection(data):
    rows = data["rows"]
    groups = {side: tuple(sorted(row["bodyId"] for row in rows if row["rootSide"] == side)) for side in LOAD}
    if (data["sha256"] != ANNOTATION_SHA or groups != LOAD or len(rows) != 4
            or any((row["type"], row["subclass"], row["entryNerve"]) !=
                   ("SNpp53", "campaniform sensilla", "ProLN") for row in rows)):
        raise ValueError("The pinned front-leg campaniform annotation rows differ")


def dp_envelope(ages, period):
    """Highest total h(age) using a finite train with minimum interspike interval."""
    bound = np.zeros(len(ages))
    for i in range(1, len(ages)):
        bound[i] = max(bound[i - 1], ages[i] + bound[max(0, i - period)])
    return bound


def finite_kernels(ticks):
    # An event emitted at tick zero is put into the synaptic trace *after*
    # voltage integration on tick DELAY. Its voltage response starts at DELAY+1.
    age = np.arange(ticks, dtype=np.int64)
    impulse = CONTACT_WEIGHT / 3. * (A**age - B**age)
    reachable_ages = np.maximum(age - DELAY, 0)
    return impulse[reachable_ages], dp_envelope(impulse, REFRACTORY)[reachable_ages]


def check_envelope():
    # Independent tiny exhaustive oracle. Larger admissible ages change the
    # peak phase, so a greedy maximum on each subinterval need not be exact.
    h = np.array([0., 1., 3., 6., 5., 4., 1., .1])
    expected = [0.]
    for j in range(1, len(h)):
        trains = (train for n in range(j + 1) for train in itertools.combinations(range(1, j + 1), n))
        expected.append(max(sum(h[i] for i in train) for train in trains
                            if all(y - x >= 3 for x, y in itertools.pairwise(train))))
    np.testing.assert_array_equal(dp_envelope(h, 3), expected)
    impulse, bound = finite_kernels(200)
    np.testing.assert_array_equal(impulse[:DELAY + 1], 0.)
    assert 0. < impulse[DELAY + 1] == bound[DELAY + 1] and bound[-1] > impulse.max()


def inputs(args):
    projection = json.loads(args.projection.read_bytes())
    validate_projection(projection)
    require_sha(args.result, LOADED_RESULT_SHA, "loaded pitch result")
    parent = json.loads(args.result.read_bytes())
    if parent["graph_sha256"] != GRAPH_ID:
        raise ValueError("The pitch trace came from a different graph")
    require_sha(args.traces, parent["traces_sha256"], "loaded pitch traces")
    for path in (args.mapping, args.pairs, *(args.graph / name for name in GRAPH_FILES)):
        if not path.is_file():
            raise FileNotFoundError(path)
    return parent


def contacts(args):
    arrays = []
    for name, digest in GRAPH_FILES.items():
        path = args.graph / name
        require_sha(path, digest, "official CSR")
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    ids, ptr, cols, counts = arrays
    if (len(ids), len(cols), len(ptr), len(counts)) != (167216, 25587572, 167217, 25587572):
        raise ValueError("Unexpected graph size")
    indices = np.searchsorted(ids, SOURCES)
    np.testing.assert_array_equal(ids[indices], SOURCES)
    require_sha(args.mapping, MAPPING_SHA, "APL cutover mapping")
    require_sha(args.pairs, PAIRS_SHA, "local pairs")
    with np.load(args.mapping, allow_pickle=False) as mapping, np.load(args.pairs, allow_pickle=False) as pairs:
        exceptional_edges = np.union1d(mapping["edge_id"], pairs["edge_ids"])
    matrix = np.zeros((len(indices), len(ids)), dtype=np.int64)
    census = {}
    for i, source in enumerate(indices):
        edges = np.flatnonzero(cols == source)
        if not len(edges):
            raise ValueError(f"Source {ids[source]} did not have any outgoing edges")
        if np.intersect1d(edges, exceptional_edges).size:
            raise ValueError(f"Source {ids[source]} has a nonordinary edge")
        targets = np.searchsorted(ptr[1:], edges, side="right")
        if np.any(np.isin(targets, [*APL, SENSORY])):
            raise ValueError(f"Source {ids[source]} has an exceptional recipient")
        matrix[i, targets] = counts[edges]
        census[str(ids[source])] = {"outgoing_pairs": len(edges), "contacts": int(matrix[i].sum()),
                                    "onto_other_sources": {str(ids[target]): int(matrix[i, target])
                                                           for target in indices if matrix[i, target]}}
    monitors = np.searchsorted(ids, (*MOTORS, *RELAYS))
    np.testing.assert_array_equal(ids[monitors], (*MOTORS, *RELAYS))
    candidate_indices = np.union1d(np.flatnonzero(np.any(matrix, axis=0)), monitors)
    candidate_indices = np.setdiff1d(candidate_indices, indices)
    return ids[candidate_indices], matrix[:, candidate_indices], census


def summarize(ids, rise, horizon):
    def peak(segment):
        if not np.any(segment):
            return {"body": None, "tick": None, "rise_mv": 0.}
        t, j = np.unravel_index(segment.argmax(), segment.shape)
        return {"body": int(ids[j]), "tick": int(t), "rise_mv": float(segment[t, j])}

    first = np.flatnonzero(np.max(rise, axis=1) >= THRESHOLD - REST)
    return {"peak_through_100ms": peak(rise), "peak_before_original_contact_loss": peak(rise[:horizon]),
            "first_potentially_recruitable_tick": int(first[0]) if len(first) else None,
            "peak_by_body_mv": {str(body): float(rise[:, np.searchsorted(ids, body)].max())
                                for body in (*MOTORS, *RELAYS)},
            "first_possible_tick_by_body": {
                str(body): next(iter(np.flatnonzero(rise[:, np.searchsorted(ids, body)] >= THRESHOLD - REST).tolist()), None)
                for body in MOTORS}}


def assess(args, parent):
    ids, weights, edges = contacts(args)
    comparisons = {}
    read = [parent["readouts"].index(body) for body in RECORDED]
    with np.load(args.traces, allow_pickle=False) as traces:
        for tilt in (-12, 12):
            for arm in ARMS:
                prefix = f"{tilt}_{arm}"
                events = traces[prefix + "_spikes"][:, read]
                if events.shape != (1000, len(RECORDED)) or not np.all((events == 0) | (events == 1)):
                    raise ValueError("Expected 100 ms of binary source events")
                force = traces[prefix + "_force"][:, int(tilt > 0)]
                lost = np.flatnonzero(force <= 1.e-12)
                horizon = int(lost[0]) if len(lost) else len(events)
                impulse, envelope = finite_kernels(len(events))
                drives = np.column_stack([np.convolve(column, impulse)[:len(events)] for column in events.T])
                baseline = drives @ weights[4:]
                windows = dict(zip(map(str, RECORDED), events.sum(axis=0).tolist(), strict=True))
                variants = {"recorded": baseline,
                            "recorded_and_right_load": baseline + np.outer(envelope, weights[2:4].sum(axis=0)),
                            "recorded_and_all_front_load": baseline + np.outer(envelope, weights[:4].sum(axis=0))}
                comparisons[prefix] = {"original_contact_first_lost_tick": horizon if len(lost) else None,
                                       "recorded_spike_counts": windows,
                                       "variants": {name: summarize(ids, rise, horizon)
                                                    for name, rise in variants.items()}}
                observed_j = [int(np.searchsorted(ids, body)) for body in (902476, 800549, *MOTORS)]
                saved_j = [parent["readouts"].index(body) for body in (902476, 800549, *MOTORS)]
                error = float(np.max(np.abs((REST + baseline[:, observed_j]) -
                                            traces[prefix + "_point_voltage"][:, saved_j])))
                if error > 1.e-9:
                    raise ValueError(f"The paired no-load replay changed in {prefix}: {error} mV")
                comparisons[prefix]["max_recorded_replay_error_mv"] = error
    return {"scope": "First ordinary recipient from rest on full MaleCNS, actual two recorded sources held fixed, "
                     "optional independent SNpp53 spikes at most one per 22 ticks, all ordinary contacts positive. "
                     "Possible means that a bound allows threshold, not that a spike was generated. "
                     "No calibrated force-to-spike transform and no imposed control commands.",
            "graph_id": GRAPH_ID, "graph_nodes": 167216, "graph_pairs": 25587572, "graph_arrays": GRAPH_FILES,
            "projection_sha256": file_sha(args.projection), "annotation_sha256": ANNOTATION_SHA,
            "loaded_result_sha256": LOADED_RESULT_SHA, "loaded_traces_sha256": parent["traces_sha256"],
            "selected_pairs_sha256": PAIRS_SHA, "apl_mapping_sha256": MAPPING_SHA,
            "source_sha256": file_sha(Path(__file__)), "projection_sources_by_leg": LOAD,
            "source_contacts": edges, "ordinary_targets_and_readouts": len(ids), "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export_cmd = commands.add_parser("export")
    export_cmd.add_argument("annotations", type=Path)
    export_cmd.add_argument("output", type=Path)
    run_cmd = commands.add_parser("run")
    for name in ("graph", "pairs", "mapping", "result", "traces", "projection", "output"):
        run_cmd.add_argument(f"--{name}", type=Path, required=True)
    run_cmd.add_argument("--check-layout", action="store_true")
    args = parser.parse_args()
    if args.command == "export":
        export(args.annotations, args.output)
    else:
        parent = inputs(args)
        check_envelope()
        if args.check_layout:
            print("worker inputs resolve and scalar envelope control passed", flush=True)
        else:
            write(args.output, assess(args, parent))


if __name__ == "__main__":
    main()

