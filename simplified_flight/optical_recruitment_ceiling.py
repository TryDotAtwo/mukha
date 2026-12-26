"""Bound whole-graph recruitment under optimistic firing of candidate optical relays."""

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
import json
from pathlib import Path

from .descending_point_closure import GRAPH_ID, ISI, PAIRS_SHA, SENSORY, PointGraph, file_sha


LPT27, LLPC2 = 11117, 40829
DNP26, DNP31 = 515575, 10264
MONITOR = (DNP26, DNP31, 36918, 520194, 13805, 11074, 800073, 800147,
           904246, 903573, 903216, 12569)
CASES = {
    "lpt27": (LPT27,),
    "llpc2": (LLPC2,),
    "both_optical_relays": (LPT27, LLPC2),
    "both_relays_plus_both_dns": (LPT27, LLPC2, DNP26, DNP31),
    "both_relays_plus_both_dns_and_flexion_dn": (LPT27, LLPC2, DNP26, DNP31, 13805),
    "known_recruiting_control_dnp07": (11513, 11704),
}


class OpticalPointGraph(PointGraph):
    """Use conservative integer contact units for the sole faster source."""

    def __init__(self, graph, pairs):
        super().__init__(graph, pairs, check_descending_annotations=False)
        with localcontext() as ctx:
            ctx.prec = 70
            a, b = Decimal("-.005").exp(), Decimal("-.02").exp()
            fast = a / (1 - a) - b / (1 - b)
            slow = max(a**age / (1 - a**ISI) - b**age / (1 - b**ISI)
                       for age in range(1, ISI + 1))
            self.fast_multiplier = int((fast / slow).to_integral_value(rounding=ROUND_CEILING))

    def contact_counts(self, edges, selected_upper):
        counts = super().contact_counts(edges, selected_upper)
        # A spike on every tick bounds every subset of a positive kernel. Use
        # this weight only after the faster cell itself joins a frontier.
        counts[self.cols[edges] == SENSORY] *= self.fast_multiplier
        return counts


def run(graph, pairs):
    owner = OpticalPointGraph(graph, pairs)
    cases = {}
    for name, sources in CASES.items():
        result, _ = owner.bounds(sources, [], selected_upper=True, monitor=MONITOR)
        cases[name] = result
        print(name, result["recruit_count_excluding_seeds"],
              {body: row["recruitment_round"] for body, row in result["motors"].items()}, flush=True)
    if not cases["known_recruiting_control_dnp07"]["recruit_count_excluding_seeds"]:
        raise AssertionError("The known recruiting control did not enter the propagation calculation")
    return {
        "scope": "Whole graph from reset, independent optimistic firing of stated seeds. All ordinary contacts "
                 "are counted as excitatory, selected contacts at most unit release, inhibitory APL skipped.",
        "graph_id": GRAPH_ID, "selected_pairs_sha256": PAIRS_SHA,
        "graph_nodes": len(owner.ids), "graph_pairs": len(owner.cols),
        "source_sha256": file_sha(Path(__file__)),
        "roof_engine_sha256": file_sha(Path(__file__).with_name("descending_point_closure.py")),
        "conditions": "No other external input, starting potentials at rest, empty queues. One spike per "
                      "22 ticks from seeds and each ordinary recruited cell. Only body 12569 may spike every "
                      "tick. Contact totals are in ordinary contact units. A cell admitted need not spike.",
        "sensory_exception_contact_multiplier": owner.fast_multiplier,
        "envelope": owner.threshold, "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "pairs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph, args.pairs)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
