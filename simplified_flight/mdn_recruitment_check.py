"""Bound recruitment of the mapped pitch motors from visual or MDN sources."""

import argparse
import json
from pathlib import Path

from simplified_flight import descending_point_closure as closure


SIZES = {"MDN": 4, "LC16": 182, "LC4": 126, "LC6": 124, "LPLC2": 185}
MONITOR = {
    "pIP1_R": 10038, "pIP1_L": 10030, "PVLP141": 10373, "PVLP141_other": 514764,
    "LT51_R": 14697, "LT51_L": 12264, "MDN_T1_relay": 802951, "INXXX023_R": 902476,
}


def export_seeds(graph, output):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.feather as feather

    manifest = json.loads(closure.require(graph / "manifest.json", closure.MANIFEST_SHA).read_bytes())
    if manifest["files"]["nodes.feather"]["sha256"] != closure.NODES_SHA:
        raise ValueError("Unexpected nodes table in original graph manifest")
    nodes = feather.read_table(closure.require(graph / "nodes.feather", closure.NODES_SHA), memory_map=True,
                               columns=["type", "somaSide", "bodyId", "compact_index"])
    rows = nodes.filter(pc.is_in(nodes["type"], value_set=pa.array(list(SIZES)))).to_pylist()
    export = {"source_sha256": closure.NODES_SHA,
              "groups": {group: [[row["bodyId"], row["compact_index"], row["somaSide"]]
                                 for row in rows if row["type"] == group] for group in SIZES}}
    validate_projection(export)
    write_result(output, export)


def validate_projection(projection):
    if projection["source_sha256"] != closure.NODES_SHA:
        raise ValueError("Unexpected annotation source")
    groups = projection["groups"]
    if {group: len(rows) for group, rows in groups.items()} != SIZES:
        raise ValueError("Unexpected source cohort size")
    all_bodies = [body for rows in groups.values() for body, _, _ in rows]
    if len(all_bodies) != len(set(all_bodies)):
        raise ValueError("Duplicate source body in the annotation projection")
    if {body: side for body, _, side in groups["MDN"]} != {10763: "R", 11288: "L", 11332: "R", 12348: "L"}:
        raise ValueError("Unexpected MDN source identities")
    return groups


def assess(graph, pairs, projection):
    groups = validate_projection(json.loads(projection.read_bytes()))
    owner = closure.PointGraph(graph, pairs, check_descending_annotations=False)
    for rows in groups.values():
        if any(owner.index(body) != index for body, index, _ in rows):
            raise ValueError("Projected body ID and pinned CSR index disagree")
    bodies = {name: tuple(row[0] for row in rows) for name, rows in groups.items()}
    looming = tuple(body for name in SIZES if name != "MDN" for body in bodies[name])
    cases = {"MDN": bodies["MDN"], "LC16": bodies["LC16"], "looming_cohorts": looming,
             "looming_and_MDN": looming + bodies["MDN"]}
    results = {}
    monitor = (*bodies["MDN"], *MONITOR.values())
    for name, sources in cases.items():
        # Give every point contact its full weight even on trainable pairs.
        metrics, _ = owner.bounds(sources, [], selected_upper=True, monitor=monitor)
        results[name] = metrics
        print(name, metrics["recruit_count_excluding_seeds"],
              "sensory_exception", metrics["sensory_exception_reached"], flush=True)
    for part, whole in (("LC16", "looming_cohorts"), ("looming_cohorts", "looming_and_MDN"),
                        ("MDN", "looming_and_MDN")):
        for category in ("motors", "named_relays"):
            for body, value in results[part][category].items():
                expanded = results[whole][category][body]
                if (value["recruitment_round"] is not None
                        and (expanded["recruitment_round"] is None
                             or expanded["recruitment_round"] > value["recruitment_round"])):
                    raise AssertionError(f"Adding sources delayed upper-envelope entry of {body}")
    return {
        "scope": "all_hop_resting_fixed_point_ceiling_for_published_MaleCNS_visual_and_MDN_sources",
        "source_sha256": closure.file_sha(Path(__file__)),
        "closure_sha256": closure.file_sha(Path(closure.__file__)),
        "graph_id": closure.GRAPH_ID, "graph_arrays": closure.GRAPH_FILES,
        "graph_nodes": len(owner.ids), "graph_pairs": len(owner.cols),
        "annotations_sha256": closure.NODES_SHA,
        "seed_projection_sha256": closure.file_sha(projection), "selected_pairs_sha256": closure.PAIRS_SHA,
        "envelope": owner.threshold, "named_relays": MONITOR,
        "assumptions": ["quiet initial state with empty queues; only source roster driven externally",
                        "all point arrivals positive and maximally effective (full contact weight even at trainable sites)",
                        "at least 22 ticks between spikes of any source included in the point bound",
                        "APL cannot contribute positive current; no other active excitatory graded path",
                        "if sensory_exception_reached, later exclusion requires a new bound"],
        "interpretation": "Eligible means possible under the bound only. The externally seeded visual cells "
                          "stand in for a visual output that the eyes have not been shown to generate.",
        "cases": results,
    }


def write_result(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-seeds")
    export.add_argument("graph", type=Path)
    export.add_argument("output", type=Path)
    run = commands.add_parser("run")
    for name in ("graph", "pairs", "projection", "output"):
        run.add_argument(name, type=Path)
    run.add_argument("--check-layout", action="store_true")
    args = parser.parse_args()
    if args.command == "export-seeds":
        export_seeds(args.graph, args.output)
    elif args.check_layout:
        for path in (args.pairs, args.projection, *(args.graph / name for name in closure.GRAPH_FILES)):
            if not path.is_file():
                raise FileNotFoundError(path)
        validate_projection(json.loads(args.projection.read_bytes()))
        print("worker inputs resolve and source roster validated", flush=True)
    else:
        write_result(args.output, assess(args.graph, args.pairs, args.projection))


if __name__ == "__main__":
    main()
