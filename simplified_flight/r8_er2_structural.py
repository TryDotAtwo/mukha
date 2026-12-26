"""Enumerate the two selected R8y bodies' exact four-edge MaleCNS routes.

The three matrix weights are structural summaries of contact counts. This
calculation has no synaptic signs or dynamics and does not assign eye rays.
"""

import argparse
from functools import lru_cache
from hashlib import file_digest
import json
from math import fsum, prod
from pathlib import Path

import numpy as np
from pyarrow import feather


GRAPH_SHA256 = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
GRAPH_FILES = {
    "manifest.json": "b30e21078c0479ac288e7f9d3b7cb2c9eb76aa3b9707f3a2b9fa6a92bb822ef3",
    "body_ids.npy": "6bad3ab247ccb08f958962dd2a3da97289822bb4fe1e345a936db1c8741e05f8",
    "indptr.npy": "e8a40f6043b5fac9d7dc8f9746c2b770672eca3f3bea37b4d8a33935752820fe",
    "indices.npy": "d24a26b19f088719ade13220f4b6d5d269633a49f20456c2a4a37942d0a72e0b",
    "synapse_counts.npy": "578f95e75aa4c86600429a05a59d43d9fa9ece67b592f97c938e1d8523f46ba1",
    "nodes.feather": "48c7e4acadf9619d83f08b31bb2062b7a9f0a5fa86429ff968aea066ced57f3f",
}
SOURCE_BODIES = (231360, 192346)
TARGET_BODIES = (26136, 21449)
TARGET_TYPES = ("ER2_b", "ER2_c")
PRE_TYPES = (("R8y",), ("Mi15",), ("MeTu3c",), ("TuBu09", "TuBu10"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def analyze(graph_dir: Path) -> dict:
    hashes = {name: sha256(graph_dir / name) for name in GRAPH_FILES}
    if hashes != GRAPH_FILES:
        mismatches = [name for name in hashes if hashes[name] != GRAPH_FILES[name]]
        raise ValueError(f"MaleCNS input differs for {mismatches}")
    ids, ptr, col, contacts = (np.load(graph_dir / name, mmap_mode="r") for name in
                               ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy"))
    annotations = feather.read_table(graph_dir / "nodes.feather", columns=["bodyId", "type", "somaSide"])
    types = np.asarray(annotations["type"].to_pylist(), dtype=object)
    sides = np.asarray(annotations["somaSide"].to_pylist(), dtype=object)
    if (not np.array_equal(ids, annotations["bodyId"].to_numpy()) or
            ids.shape != (167216,) or col.shape != (25587572,) or contacts.shape != col.shape or
            ptr.shape != (len(ids) + 1,) or ptr[0] != 0 or ptr[-1] != len(col)):
        raise ValueError("Unexpected MaleCNS ordering or shape")
    source_indices = np.searchsorted(ids, SOURCE_BODIES)
    target_indices = np.searchsorted(ids, TARGET_BODIES)
    if (not np.array_equal(ids[source_indices], SOURCE_BODIES) or not (types[source_indices] == "R8y").all() or
            not np.array_equal(ids[target_indices], TARGET_BODIES) or
            not np.array_equal(types[target_indices], TARGET_TYPES) or not (sides[target_indices] == "R").all()):
        raise ValueError("Unexpected body ID, type, or side in the fixed path endpoints")
    source_set = set(map(int, source_indices))

    @lru_cache(maxsize=None)
    def upstream(post: int, stage: int) -> tuple:
        start, end = map(int, ptr[post:post + 2])
        pre_indices = col[start:end]
        counts = contacts[start:end]
        eligible = np.isin(types[pre_indices], PRE_TYPES[stage])
        if stage:
            eligible &= sides[pre_indices] == "R"
        all_total = int(counts.sum())
        family_total = int(counts[eligible].sum())
        paths = []
        for local in np.flatnonzero(eligible):
            pre = int(pre_indices[local])
            count = int(counts[local])
            edge = {"csr_index": start + int(local), "pre": int(ids[pre]), "post": int(ids[post]),
                    "contacts": count, "post_all_incoming_contacts": all_total,
                    "post_preceding_type_incoming_contacts": family_total}
            if stage:
                paths.extend(prefix + (edge,) for prefix in upstream(pre, stage - 1))
            elif pre in source_set:
                paths.append((edge,))
        return tuple(paths)

    pairs = []
    for target in target_indices:
        routes = upstream(int(target), 3)
        for source in SOURCE_BODIES:
            paths = []
            for edges in routes:
                if edges[0]["pre"] != source:
                    continue
                contact_product = prod(edge["contacts"] for edge in edges)
                paths.append({
                    "bodies": [source] + [edge["post"] for edge in edges],
                    "edges": edges,
                    "contact_product": contact_product,
                    "all_input_fraction_product": contact_product / prod(
                        edge["post_all_incoming_contacts"] for edge in edges),
                    "typed_input_fraction_product": contact_product / prod(
                        edge["post_preceding_type_incoming_contacts"] for edge in edges),
                })
            paths.sort(key=lambda path: (-path["contact_product"], path["bodies"]))
            pairs.append({
                "source": source, "target": int(ids[target]), "path_count": len(paths),
                "contact_product_sum": sum(path["contact_product"] for path in paths),
                "all_input_fraction_sum": fsum(path["all_input_fraction_product"] for path in paths),
                "typed_input_fraction_sum": fsum(path["typed_input_fraction_product"] for path in paths),
                "paths": paths,
            })

    matrices = {}
    for field in ("path_count", "contact_product_sum", "all_input_fraction_sum", "typed_input_fraction_sum"):
        rows = [[pair[field] for pair in pairs if pair["target"] == target] for target in TARGET_BODIES]
        matrices[field] = {"matrix": rows, "within_row_a_minus_b_over_sum": [(a - b) / (a + b) for a, b in rows]}

    return {
        "scope": "Exact four-edge typed path enumeration within the pinned graph. Structural, unsigned, no physiology.",
        "graph_sha256": GRAPH_SHA256, "input_sha256": hashes, "code_sha256": sha256(Path(__file__)),
        "columns_r8y_body_id": SOURCE_BODIES, "rows_er2_body_id": TARGET_BODIES, "row_types": TARGET_TYPES,
        "selection": "Exact R8y endpoints. Right soma for every intermediate and ER2. Any edge with the listed type at each stage.",
        "stage_types": PRE_TYPES + (TARGET_TYPES,),
        "typed_denominator": "All retained inputs of the preceding stage type(s), including all R8y at first edge and restricted to right soma at later edges.",
        "matrices": matrices, "pairs": pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.dumps(analyze(args.graph), indent=2, allow_nan=False) + "\n"
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
