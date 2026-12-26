"""Calculate the first-hop interspike-interval ceiling from the MDN closure."""

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path


def bounds(receipt):
    raw = receipt.read_bytes()
    table = json.loads(raw)
    case = table["cases"]["MDN"]
    if (table["graph_nodes"], table["graph_pairs"], sorted(case["sources"])) != (
            167216, 25587572, [10763, 11288, 11332, 12348]):
        raise ValueError("Expected MDN closure on the full graph")
    target = case["top_direct"][0]
    if target != {"body": 802951, "contacts": 271}:
        raise ValueError("Strongest ordinary MDN target has changed")
    with localcontext() as ctx:
        ctx.prec = 70
        a, b = Decimal("-.005").exp(), Decimal("-.02").exp()
        scale = Decimal(".02") * target["contacts"] / 3

        def packed_peak(isi):
            return scale * max(a**age / (1 - a**isi) - b**age / (1 - b**isi)
                               for age in range(1, isi + 1))

        # The single-event contribution peaks after ~92 ticks. The finite
        # search encompasses the continuous maximum and its adjacent integers.
        peak_age = (Decimal(4).ln() / Decimal(".015"))
        ages = int(peak_age), int(peak_age) + 1
        one = scale * max(a**age - b**age for age in ages)
        periods = (22, 38, 39, 100, 625, 1000)
        ceilings = dict((isi, packed_peak(isi)) for isi in periods)
        if not ceilings[39] < Decimal(7) < ceilings[38]:
            raise AssertionError("3.9 ms boundary is not supported")
        if abs(float(ceilings[22]) - target["contacts"] * table["envelope"]["peak_mv_per_contact"]) > 1e-14:
            raise AssertionError("The 22-tick limit disagrees with the full-graph assay")
    return {
        "parent_sha256": hashlib.sha256(raw).hexdigest(), "graph_id": table["graph_id"],
        "strongest_ordinary_target": target, "threshold_above_rest_mv": 7.0, "tick_s": .0001,
        "voltage_upper_mv_one_event_per_mdn": float(one),
        "voltage_upper_mv_by_minimum_isi_ticks": {i: float(v) for i, v in ceilings.items()},
        "first_ordinary_event_excluded_at_minimum_isi_ticks": 39,
        "scope": "Only four MDN sources, rest, empty queues, maximally aligned positive point effects. "
                 "The minimum spacing applies to each source separately. No real MDN ISI is assumed.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = bounds(args.receipt)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
