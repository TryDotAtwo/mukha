"""Resolve the whole-type chemical egress used by the Silies L4 assay."""

from io import BytesIO
from pathlib import Path

import numpy as np
from pyarrow.feather import read_table

from .flight_vision import _pinned_bytes
from .resident_lamina_ort_check import route_edges
from .resident_ort_pilot import _projection_pairs


# Raw pair/contact counts before any intervention. The prior diagnostic
# removed just 299 direct L2→L4 pairs on its selected readout population.
_EXPECTED = {
    "R1-R6": {
        "bodies": 3377, "bodies_with_egress": 3362,
        "all": (14838, 249164), "point": (6560, 27518),
        "ort_l1": (3267, 102940), "ort_l2": (3274, 107452),
        "ort_l3": (1737, 11254), "lamina_to_tm": (0, 0),
        "to_selected_l4": (184, 239), "to_all_l4": (1437, 1947),
    },
    "L2": {
        "bodies": 1779, "bodies_with_egress": 1779,
        "all": (72717, 1249025), "point": (68497, 1090668),
        "ort_l1": (0, 0), "ort_l2": (0, 0), "ort_l3": (0, 0),
        "lamina_to_tm": (4220, 158357),
        "to_selected_l4": (299, 2604), "to_all_l4": (3650, 23022),
    },
}


def resolve_egress(args, ctx, paths, l3_edges):
    """Partition each whole-type cut through the intact assay's route owners.

    The caller has already validated the MaleCNS and path inputs. Call before
    changing any weight. Returned tm_t5 IDs follow runtime projection order.
    """
    from male_cns_artificial_profile_20261122 import MAPPING_SHA

    ids, ptr, pre, counts = (ctx[key] for key in ("ids", "row", "col", "counts"))
    table = read_table(Path(args.graph_dir) / "nodes.feather",
                       columns=["bodyId", "compact_index", "type"]).to_pydict()
    compact = np.asarray(table["compact_index"], dtype=np.int64)
    if (not np.array_equal(np.sort(compact), np.arange(len(ids))) or
            not np.array_equal(ids[compact], table["bodyId"])):
        raise ValueError("egress cell annotations disagree with the active MaleCNS indices")
    types = np.empty(len(ids), dtype=object)
    types[compact] = table["type"]

    mapping = Path(args.boundary_dir) / "apl_full_graph_cutover_mapping.npz"
    with np.load(BytesIO(_pinned_bytes(mapping, MAPPING_SHA)), allow_pickle=False) as source:
        apl = source["edge_id"]
    local = ctx["pairs"]["edge_ids"]
    ort, _, post, _, _ = route_edges(
        ctx, {"l1": Path(args.l1_edges), "l2": Path(args.l2_edges)}, apl)
    ort_l1 = ort[types[post] == "L1"]
    ort_l2 = ort[types[post] == "L2"]
    if len(ort_l1) + len(ort_l2) != len(ort):
        raise ValueError("an Ort receiver is outside the L1/L2 classes")

    occupied = set(np.concatenate((apl, local, ort)))
    ort_l3, _, _, _ = _projection_pairs(ctx, paths["retina_to_l3"], occupied)
    occupied.update(ort_l3)
    candidate, _, l4_nodes, _ = _projection_pairs(
        ctx, [(pre_body, post_body, n) for pre_body, post_body, _, n in l3_edges], occupied)
    if not np.array_equal(candidate, [edge for _, _, edge, _ in l3_edges]):
        raise ValueError("L3→L4 egress owner differs from the verified candidate edges")
    occupied.update(candidate)
    lamina_tm, _, _, _ = _projection_pairs(ctx, paths["lamina_to_tm"], occupied)
    occupied.update(lamina_tm)
    tm_t5, _, _, _ = _projection_pairs(ctx, paths["tm_to_t5"], occupied)
    medulla = np.concatenate((lamina_tm, tm_t5))
    owners = {"ort_l1": ort_l1, "ort_l2": ort_l2, "ort_l3": ort_l3,
              "lamina_to_tm": lamina_tm, "tm_to_t5": tm_t5,
              "l3_l4": candidate, "apl": apl, "local": local}
    owned = np.concatenate(tuple(owners.values()))
    if len(np.unique(owned)) != len(owned):
        raise ValueError("an egress pair has several runtime owners")

    l4_selection = np.zeros(len(ids), dtype=bool)
    l4_selection[l4_nodes] = True
    blocked, details = {}, {}
    for family, expected in _EXPECTED.items():
        members = types == family
        outgoing = np.flatnonzero(members[pre])
        point = np.setdiff1d(outgoing, owned)
        groups = {name: index[members[pre[index]]] for name, index in owners.items()}
        if any(len(groups[name]) for name in ("tm_to_t5", "l3_l4", "apl", "local")):
            raise ValueError(f"{family} has egress through an unsupported owner")
        if np.any(ctx["weight"][outgoing] == 0.):
            raise ValueError(f"{family} egress census requires the intact weights")
        groups.update(all=outgoing, point=point)

        receivers = np.searchsorted(ptr[1:], outgoing, side="right")
        stats = {"bodies": int(members.sum()), "bodies_with_egress": len(np.unique(pre[outgoing]))}
        targets = {"to_selected_l4": outgoing[l4_selection[receivers]],
                   "to_all_l4": outgoing[types[receivers] == "L4"]}
        observed = {name: (len(index), int(counts[index].sum()))
                    for name, index in {**groups, **targets}.items()}
        census = {**stats, **observed}
        for name, value in expected.items():
            if census[name] != value:
                raise ValueError(f"{family} {name} census found {census[name]}, expected {value}")
        blocked[family] = {"point": point, "tm_t5": medulla[members[pre[medulla]]], "all": outgoing}
        report = {name: {"pairs": pairs, "contacts": contacts}
                  for name, (pairs, contacts) in observed.items()}
        details[family] = {**stats, "owners": {name: report[name] for name in groups},
                           **{name: report[name] for name in targets}}
    return blocked, details
