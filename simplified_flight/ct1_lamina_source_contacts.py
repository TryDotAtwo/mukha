"""Compare source photoreceptor contacts with the pinned CSR at 11 L2/L3 cells."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from pyarrow.feather import read_table

from .t5_ct1_contacts import Source, confident
from .vs_visual_population import Anatomy


BODY_ANNOTATIONS_SHA = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"
TARGETS = (33798, 36762, 30010, 78711, 82430, 83829, 71449, 127598, 79000, 71978, 76571)
POSITIVE_R16 = {71978: 2, 76571: 5}


def native_types(path):
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != BODY_ANNOTATIONS_SHA:
            raise ValueError("full annotated body table differs")
    rows = read_table(path, columns=["bodyId", "type", "flywireType"]).to_pydict()
    types = {int(body): (family or "R7R8_unclear", label) for body, label, family in
             zip(rows["bodyId"], rows["type"], rows["flywireType"], strict=True)
             if family in ("R1-6", "R7", "R8") or label == "R7R8_unclear"}
    if not types:
        raise ValueError("retinal labels missing from original body table")
    return types


def run(graph, retinal, annotations, source_shards=None):
    anatomy = Anatomy(graph, retinal)
    types = native_types(annotations)
    if any(types.get(body) != ("R1-6", "R1-R6") for body in anatomy.receptors):
        raise ValueError("inconsistent outer photoreceptor membership")
    source = Source(pinned=source_shards)
    layer = source.legend("optic_layer")
    rows = {}
    for target in TARGETS:
        if anatomy.kind[target] not in ("L2", "L3") or anatomy.side[target] != "R":
            raise ValueError(f"unexpected lamina target {target}")
        incoming = Counter({body: count for body, _, count in anatomy.inputs(target) if body in types})
        original, ids = source.related("body_post", target)
        good = confident(original)
        counts = Counter()
        contacts = []
        for i, record in enumerate(original):
            pre = int(record["body_pre_u32"])
            if pre not in types:
                continue
            family, subtype = types[pre]
            if good[i]:
                counts[pre] += 1
            layer_id = int(record["optic_layer"])
            contacts.append({"annotation_id": str(ids[i]), "body_pre": pre, "retinal_family": family,
                             "retinal_type": subtype,
                             "confidence": [float(record["conf_pre"]), float(record["conf_post"])],
                             "passes_0_5": bool(good[i]), "optic_layer": layer.get(layer_id, str(layer_id)),
                             "post_xyz_voxel": record["post_xyz"].tolist()})
        # Source rows for bodies outside the preserved population are catalogued separately.
        included = Counter({body: count for body, count in counts.items() if body in anatomy.lookup})
        if incoming != included:
            raise ValueError(f"source/CSR qualified retinal counts differ on {target}: {incoming} != {included}")
        r16 = sum(count for body, count in incoming.items() if types[body][0] == "R1-6")
        if r16 != POSITIVE_R16.get(target, 0):
            raise ValueError(f"R1–R6 source control differs on {target}")
        rows[target] = {"family": anatomy.kind[target], "hex": anatomy.hexes[target],
                        "graph_retinal_contacts": dict(incoming), "all_source_retinal_contacts": contacts,
                        "indexed_incoming_contacts": len(original),
                        "indexed_contacts_below_0_5": int(np.count_nonzero(~good)),
                        "unassigned_presynaptic_contacts": int(np.count_nonzero(original["body_pre_u32"] == 0))}
    return {"schema": "mukha.ct1-missing-lamina-source.v1", "source_info_sha256": source.info_sha256,
            "source_annotations_sha256": BODY_ANNOTATIONS_SHA, "gcs_shards": source.shards,
            "gcs_ranges": source.requests, "gcs_transfer_bytes": source.transfer_bytes,
            "source_and_candidate_retinal_counts_equal": True, "targets": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "retinal", "annotations", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--previous", type=Path, help="reuse the previous audit's GCS generations")
    args = parser.parse_args()
    previous = json.loads(args.previous.read_bytes()) if args.previous else None
    value = run(args.graph, args.retinal, args.annotations, previous["gcs_shards"] if previous else None)
    if previous and (value["gcs_ranges"] != previous["gcs_ranges"] or
                     value["source_info_sha256"] != previous["source_info_sha256"]):
        raise ValueError("publisher contact extraction differs from its prior fingerprint")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
    print("Reconciled targets", len(value["targets"]), "transferred bytes", value["gcs_transfer_bytes"])


if __name__ == "__main__":
    main()
