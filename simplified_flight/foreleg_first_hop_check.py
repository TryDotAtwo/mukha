"""Test fixed-profile resting recruitment from annotated foreleg input cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from simplified_flight import descending_point_closure as closure
from simplified_flight.mdn_first_hop_bound import bounds as mdn_spacing_bounds
from remote_work.hige_order_20261106.male_cns_candidate_bundle_20261122.male_cns_artificial_profile_20261122 import (
    APL, GRAPH_FILES, require_sha,
)


EDGE_SHA = "c1df50ebfa1feffa13039c4e6d03d03636133c1960fd61d8f12bbc16f1482efe"
APL_SHA = "ff39736df46580ca41a81a8c5590d8920f730ff783b4ffa076a9fc44e9bf6a4b"
LEFT = (817697, 821306, 908487, 912317)
RIGHT_TYPES = ("SNpp39", "SNpp41", "SNpp51", "SNpp53")


def analyse(graph, incident, pairs, apl, mdn_result=None):
    graph_manifest = json.loads(closure.require(graph / "manifest.json", closure.MANIFEST_SHA).read_bytes())
    if any(graph_manifest["files"][name]["sha256"] != digest for name, digest in GRAPH_FILES.items()):
        raise ValueError("Graph file declaration differs")
    incident_manifest = json.loads((incident / "manifest.json").read_bytes())
    if (incident_manifest["graph_manifest_sha256"] != closure.MANIFEST_SHA
            or incident_manifest["independent_incident_union_exact"] is not True):
        raise ValueError("Incident index is not the accepted complete view")
    meta = feather.read_table(closure.require(graph / "nodes.feather", closure.NODES_SHA),
                              memory_map=True, columns=["bodyId", "type", "rootSide", "entryNerve"])
    t1 = meta.filter(pc.and_(pc.equal(meta["entryNerve"], "ProLN"), pc.equal(meta["rootSide"], "R")))
    groups = {"left_throttle_diagnostic": LEFT}
    groups.update({name: tuple(t1.filter(pc.equal(t1["type"], name))["bodyId"].to_pylist())
                   for name in RIGHT_TYPES})
    if [len(groups[name]) for name in RIGHT_TYPES] != [5, 2, 1, 2]:
        raise ValueError("Right ProLN cohort changed")
    groups["right_all_four_annotations"] = sum((groups[name] for name in RIGHT_TYPES), ())
    groups["bilateral_test_inputs"] = LEFT + groups["right_all_four_annotations"]
    all_sources = set(groups["bilateral_test_inputs"])
    table = feather.read_table(closure.require(incident / "edges.feather", EDGE_SHA), memory_map=True,
                               columns=["pre_body_id", "post_body_id", "pre_graph_index", "post_graph_index",
                                        "csr_edge_index", "synapse_count"])
    table = table.filter(pc.is_in(table["pre_body_id"], value_set=pa.array(sorted(all_sources))))
    ids, rows, cols, counts = (np.load(graph / name, mmap_mode="r", allow_pickle=False)
                               for name in GRAPH_FILES)
    pre, post, pi, pj, edge, syn = (table[name].to_numpy() for name in table.column_names)
    np.testing.assert_array_equal(ids[pi], pre)
    np.testing.assert_array_equal(ids[pj], post)
    np.testing.assert_array_equal(cols[edge], pi)
    np.testing.assert_array_equal(counts[edge], syn)
    if (not np.all((edge >= rows[pj]) & (edge < rows[pj + 1])) or len(set(edge)) != len(edge)
            or set(int(v) for v in pre) != all_sources):
        raise ValueError("An incident edge is outside its declared CSR row or a source is unrepresented")
    require_sha(pairs, closure.PAIRS_SHA, "local trainable pairs")
    require_sha(apl, APL_SHA, "APL replaced pairs")
    with np.load(pairs, allow_pickle=False) as data:
        selected_edges = data["edge_ids"]
    with np.load(apl, allow_pickle=False) as data:
        apl_edges = data["edge_id"]
    apl_bodies = set(map(int, ids[APL]))
    sensory_exception = int(ids[closure.SENSORY])
    special = (*sorted(apl_bodies), sensory_exception)
    envelope = closure.envelope()
    bound = envelope["peak_mv_per_contact"]
    results, incoming_by_case = {}, {}
    for name, sources in groups.items():
        use = np.isin(pre, sources)
        incoming = Counter()
        for body, weight in zip(post[use], syn[use], strict=True):
            incoming[int(body)] += int(weight)
        incoming_by_case[name] = incoming
        others = {body: count for body, count in incoming.items() if body not in sources}
        top = sorted(others.items(), key=lambda pair: (-pair[1], pair[0]))[:5]
        special_targets = [body for body in special if body in others]
        selected_count = int(np.intersect1d(edge[use], selected_edges).size)
        apl_count = int(np.intersect1d(edge[use], apl_edges).size)
        results[name] = {
            "external_source_ids": sources, "ordinary_and_special_outgoing_pairs": int(use.sum()),
            "all_targets_including_sources": len(incoming), "strongest_non_source_targets": top,
            "ordinary_max_direct_mv": top[0][1] * bound,
            "direct_motor_contact_counts": {str(body): incoming[body] for body in (*closure.MOTORS, 815344)},
            "special_targets": special_targets, "selected_edges": selected_count, "apl_edges": apl_count,
            "first_non_source_spike_excluded": (
                not special_targets and apl_count == 0 and top[0][1] < envelope["contacts_for_strict_eligibility"]
            ),
        }
    combined, mdn_parent = {}, None
    if mdn_result is not None:
        # For destinations with leg inputs use their exact overlap within the
        # pinned CSR. Every other target has at most the tested MDN-alone peak.
        mdn = mdn_spacing_bounds(mdn_result)
        mdn_parent = mdn["parent_sha256"]
        if mdn["graph_id"] != closure.GRAPH_ID:
            raise ValueError("MDN result refers to a different graph")
        mdn_bodies = (10763, 11288, 11332, 12348)
        combined_sources = all_sources.union(mdn_bodies)
        mdn_ids = np.searchsorted(ids, mdn_bodies)
        np.testing.assert_array_equal(ids[mdn_ids], mdn_bodies)

        def mdn_contacts(body):
            compact = int(np.searchsorted(ids, body))
            interval = slice(rows[compact], rows[compact + 1])
            return int(counts[interval][np.isin(cols[interval], mdn_ids)].sum())

        incoming = incoming_by_case["bilateral_test_inputs"]
        special_targets = ([sensory_exception] if sensory_exception not in combined_sources and
                           (incoming[sensory_exception] or mdn_contacts(sensory_exception)) else [])
        contacts = [(body, count, mdn_contacts(body)) for body, count in incoming.items()
                    if body not in combined_sources and body not in apl_bodies]
        for isi, peak in mdn["voltage_upper_mv_by_minimum_isi_ticks"].items():
            unit = peak / mdn["strongest_ordinary_target"]["contacts"]
            mv, body, leg, dn = max((left * bound + right * unit, body, left, right)
                                    for body, left, right in contacts)
            if peak > mv:
                mv, body, leg, dn = (peak, mdn["strongest_ordinary_target"]["body"], 0,
                                     mdn["strongest_ordinary_target"]["contacts"])
            combined[str(isi)] = {"highest_candidate_mv": mv, "body": body, "leg_contacts": leg,
                                  "mdn_contacts": dn, "sensory_exception_targets": special_targets,
                                  "first_non_source_ordinary_spike_excluded": not special_targets and mv < 7.0}
    return {"scope": "resting with empty queues, no other drive and ordinary excitatory upper envelope",
            "graph_id": closure.GRAPH_ID, "graph_manifest_sha256": closure.MANIFEST_SHA,
            "incident_sha256": EDGE_SHA, "selected_pairs_sha256": closure.PAIRS_SHA,
            "apl_pairs_sha256": APL_SHA, "envelope": envelope, "cases": results,
            "mdn_parent_sha256": mdn_parent,
            "bilateral_plus_mdn_by_minimum_mdn_isi_ticks": combined}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("graph", "incident", "pairs", "apl", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--mdn-result", type=Path)
    args = parser.parse_args()
    result = analyse(args.graph, args.incident, args.pairs, args.apl, args.mdn_result)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
