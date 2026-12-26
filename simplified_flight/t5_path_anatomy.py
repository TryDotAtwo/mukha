"""Pinned right-eye OFF-path slice of MaleCNS v1.0 on the incoming CSR.

The compact graph is authenticated by the normal full-graph loader. These data
identify existing pairs and sampler rows. They specify neither local CT1 cable
geometry nor a preferred direction, synaptic strength, or absolute optical
calibration for an individual T5.
"""

from typing import NamedTuple

import numpy as np


GRAPH_ID = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
EYE_SHAPE = (96, 192, 3)
T5_BODIES = (117828, 126817)  # T5c_R and T5d_R, no assignedOlHex1/2 for either.


class Field(NamedTuple):
    hex: tuple[int, int]
    azimuth_elevation_deg: tuple[float, float]
    pixels: tuple[tuple[int, int], ...]  # Zero-based (image row, image column).
    receptors: tuple[int, ...]
    l1: int
    l2: int
    l3: int


class Edge(NamedTuple):
    csr_index: int
    pre: int
    post: int
    contacts: int


LOW_FIELD = Field((9, 10), (-8.94736842105263, -20.),
                  ((58, 90), (58, 91), (59, 90), (59, 91)),
                  (220024, 230080, 239239, 253039, 259247, 261897), 31928, 32670, 127598)
HIGH_FIELD = Field((10, 12), (-8.94736842105263, -16.),
                   ((56, 90), (56, 91), (57, 90), (57, 91)),
                   (176907, 177040, 187282, 203718, 249253), 32280, 27764, 66997)
# Center shares one sample pixel with each of the two vertical test fields.
CENTER_FIELD = Field((9, 11), (-7.894736842105262, -18.),
                     ((57, 91), (57, 92), (58, 91), (58, 92)),
                     (159278, 168283, 204315, 206683, 229757, 293163), 27465, 27434, 68364)

# Rows cover the enrolled receptors in each field. The ordinary Ort owner
# already replaces these exact pairs along with the rest of its pinned table.
R16_TO_L2 = (
    Edge(7561186, 220024, 32670, 19), Edge(7561187, 230080, 32670, 12),
    Edge(7561188, 239239, 32670, 25), Edge(7561189, 253039, 32670, 9),
    Edge(7561190, 259247, 32670, 27), Edge(7561191, 261897, 32670, 16),
    Edge(6602304, 176907, 27764, 31), Edge(6602305, 177040, 27764, 39),
    Edge(6602306, 187282, 27764, 26), Edge(6602307, 203718, 27764, 17),
    Edge(6602308, 249253, 27764, 15),
    Edge(6535848, 159278, 27434, 33), Edge(6535849, 168283, 27434, 26),
    Edge(6535850, 204315, 27434, 22), Edge(6535851, 206683, 27434, 28),
    Edge(6535852, 229757, 27434, 23), Edge(6535853, 293163, 27434, 23),
)

EXISTING_L2_TO_TM2 = (Edge(10317543, 27434, 50549, 137), Edge(10317549, 32670, 50549, 2))
ADDITIONAL_L2_TO_TM = (
    Edge(10483191, 27434, 51804, 7), Edge(10483195, 32670, 51804, 150),
    Edge(10361551, 27764, 50873, 121),
    Edge(9441554, 27434, 44375, 1), Edge(9441557, 32670, 44375, 139),
    Edge(10318423, 27434, 50556, 124), Edge(10318427, 32670, 50556, 1),
    Edge(10054290, 27764, 48598, 138),
    Edge(13230350, 27434, 75229, 23), Edge(13230351, 27764, 75229, 11),
    Edge(13230360, 32670, 75229, 36),
    Edge(15596030, 27434, 104135, 42), Edge(15596032, 27764, 104135, 41),
    Edge(15596041, 32670, 104135, 30),
)
L2_TO_TM = EXISTING_L2_TO_TM2 + ADDITIONAL_L2_TO_TM

# Known, L2-driven sources only. Both Tm4 bodies pool both exposure positions.
PILOT_TM_TO_T5 = (
    Edge(16458031, 44375, 117828, 6), Edge(16458038, 48598, 117828, 1),
    Edge(16458041, 50556, 117828, 9),
    Edge(16458040, 50549, 117828, 18), Edge(16458042, 50873, 117828, 6),
    Edge(16458045, 51804, 117828, 1),
    Edge(16458057, 75229, 117828, 10), Edge(16458070, 104135, 117828, 8),
    Edge(16942263, 44375, 126817, 1), Edge(16942272, 50556, 126817, 15),
    Edge(16942271, 50549, 126817, 21), Edge(16942274, 51804, 126817, 6),
    Edge(16942282, 75229, 126817, 9), Edge(16942291, 104135, 126817, 13),
)
TM_BODIES = (51804, 50549, 50873, 44375, 50556, 48598, 75229, 104135)
T5_MONITOR_BODIES = (LOW_FIELD.l2, CENTER_FIELD.l2, HIGH_FIELD.l2, *TM_BODIES, *T5_BODIES)

# The low R(9,10) L3 has no retained annotated input from R1–R6, L1, or L2.
# The high and center pairs below are available anatomically, outside this
# excitation-only L2 model. The Tm9 bodies also receive CT1 and other inputs.
SAMPLED_R16_TO_L3 = (
    Edge(12354845, 176907, 66997, 2), Edge(12354846, 177040, 66997, 6),
    Edge(12354847, 187282, 66997, 3), Edge(12354848, 249253, 66997, 4),
    Edge(12507458, 159278, 68364, 2), Edge(12507460, 168283, 68364, 4),
    Edge(12507461, 204315, 68364, 3), Edge(12507462, 206683, 68364, 5),
    Edge(12507463, 229757, 68364, 1), Edge(12507464, 293163, 68364, 3),
)
L3_TO_TM9 = (Edge(14743095, 127598, 92079, 41), Edge(15146597, 68364, 97599, 23),
             Edge(14343304, 66997, 87010, 33))
TM9_TO_T5 = (
    Edge(16458065, 92079, 117828, 15), Edge(16458067, 97599, 117828, 16),
    Edge(16942288, 92079, 126817, 2), Edge(16942290, 97599, 126817, 7),
    Edge(16942285, 87010, 126817, 22),
)

# CT1 10009 has no single assignedOlHex1/2. These are whole-body aggregates.
# Its 11,526 incoming pairs / 81,318 contacts cannot be pooled as one column.
CT1_TO_T5 = (Edge(16458010, 10009, 117828, 22), Edge(16942244, 10009, 126817, 22))
CT1_TO_TM9 = (Edge(14743057, 10009, 92079, 12), Edge(15146582, 10009, 97599, 10),
              Edge(14343272, 10009, 87010, 10))
CT1_EXAMPLE_INPUTS = (
    Edge(9940, 92079, 10009, 36), Edge(10667, 97599, 10009, 27), Edge(9465, 87010, 10009, 32),
    Edge(6843, 44375, 10009, 6), Edge(7321, 50556, 10009, 8), Edge(7165, 48598, 10009, 6),
    Edge(7319, 50549, 10009, 2), Edge(13914, 117828, 10009, 5), Edge(15217, 126817, 10009, 3),
)

# Whole-body counts by Tm2, Tm9, Tm1, Tm4, CT1. The relay replaces a subset.
T5_TYPED_CONTACT_TOTALS = {117828: (59, 45, 27, 27, 22), 126817: (35, 53, 26, 32, 22)}
TM2_50549_TO_T5CD = (
    Edge(16458040, 50549, 117828, 18), Edge(17043940, 50549, 128911, 13),
    Edge(17420938, 50549, 136995, 4), Edge(16846036, 50549, 124928, 2),
    Edge(17191276, 50549, 131864, 2), Edge(16686004, 50549, 122029, 1),  # T5c
    Edge(16942271, 50549, 126817, 21), Edge(17188340, 50549, 131808, 7),
    Edge(16544587, 50549, 119398, 2), Edge(16231838, 50549, 114021, 1),
    Edge(16883952, 50549, 125653, 1), Edge(17021800, 50549, 128503, 1),  # T5d
)


def verify_pairs(ctx, records, *, reserved_edges=()):
    """Return CSR coordinates for selected, ordinary, previously unowned pairs.

    Use the canonical `load_graph` context. The caller supplies any additional
    reserved nonlocal edges before replacing a stage; APL and local induction
    ownership are checked here. The world is post-row CSR.
    """
    edge, pre_body, post_body, counts = np.asarray(records, dtype=np.int64).T
    ids, indptr, indices, contact_counts = (ctx[key] for key in ("ids", "row", "col", "counts"))
    if (len(ids) != 167216 or len(indices) != 25587572 or
            not np.array_equal(ids[[502, 904]], [10540, 10977]) or
            len(np.unique(edge)) != len(edge) or np.any(edge < 0) or np.any(edge >= len(indices))):
        raise ValueError("expected distinct in-range pairs on the pinned MaleCNS graph")
    pre = indices[edge]
    post = np.searchsorted(indptr[1:], edge, side="right")
    if (not np.array_equal(ids[pre], pre_body) or not np.array_equal(ids[post], post_body) or
            not np.array_equal(contact_counts[edge], counts) or
            not np.array_equal(ctx["weight"][edge], counts * .02) or
            np.isin(ids[pre], (10540, 10977)).any() or np.isin(ids[post], (10540, 10977)).any() or
            np.isin(edge, ctx["pairs"]["edge_ids"]).any() or np.isin(edge, reserved_edges).any()):
        raise ValueError("OFF path pair anatomy or runtime ownership differs")
    return edge, pre, post, counts
