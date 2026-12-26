# Binocular coverage at the physical cockpit

The observed zero on the left is explained at the input boundary. Of the
163 distinct left columns whose simulated view changes under at least one
imposed pitch sign, **zero** have a direct R1–6 edge to a coordinate-bearing
L1, L2 or L3 at that column. The two signs affect 157 and 129 columns and
overlap on 123. There are matching L1 and L2 labels on 156 and 127 of them.
On the right 127 columns change in the union, 44 have some anatomical
support and 33 satisfy the original two-path criterion. The 11 additional
columns are unresolved candidates. They were not turned into inputs.

| Side | Atlas | Selected columns | Any direct anchor | Changing for either sign | Of these selected | Of these any anchor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 850 | 272 | 285 | 163 | 0 | 0 |
| R | 846 | 455 | 488 | 127 | 33 | 44 |

[Coverage code](../../simplified_flight/retinal_anchors.py) ·
[Original contacts](https://github.com/TryDotAtwo/mukha/actions/runs/51984593645)

This counted all 3,377 typed R1–6 cells, including inputs excluded by
the original registration. No assigned L3 on the left contributed an
anchor. The conclusion is about graph edges with known target coordinates.
It leaves unassigned lamina cells, tissue omitted in reconstruction,
other photoreceptors and optical registration uncertainty open.
The [MaleCNS visual-pathway study](https://www.biorxiv.org/content/10.64898/2025.12.22.696097v1.full)
also reports incomplete lamina coverage. A left lamina neuron can have a
valid coordinate even when its photoreceptor inputs are missing. Inferring
new edges from neighboring columns would change the original graph.

## Physical pose controls

[Code](../../simplified_flight/registered_gaze.py) ·
[Exposure comparison](https://github.com/TryDotAtwo/mukha/actions/runs/51984093945)

The raw calibration, identities, exact column list, coverage and camera
match the original. The lower elevation summary of the left eye changed
from −52.84760918387925 to −52.84760918387926 degrees between runs. An
earlier metadata check stopped before measurement. The live and serialized
column tuples are now compared as JSON arrays. All three 50 × 3,132
projected exposure matrices agree with the saved parent at zero maximum
absolute difference. The complete FlyMimic model identity and both initial
eye transforms match. The only differences below are imposed neck commands
applied in MuJoCo for 120 ms, with a separate neutral preparation. This
neither demonstrates spontaneous gaze nor covers every reachable pose.

| Pose | Left affected R1–6 (+/−) | Right affected R1–6 (+/−) | Right differing across signs |
| --- | --- | --- | ---: |
| Original | 0 / 0 | 112 / 106 | 123 |
| Neutral | 0 / 0 | 112 / 106 | 123 |
| Yaw left | 0 / 0 | 116 / 122 | 133 |
| Yaw right | 0 / 0 | 104 / 92 | 115 |
| Pitch up | 0 / 0 | 94 / 93 | 110 |
| Pitch down | 0 / 0 | 103 / 114 | 123 |

![Column coverage under two physical poses](https://github.com/TryDotAtwo/mukha/releases/download/sensory-access-20261226/gaze.png)

Plot and adapted maps under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
[Eyemap Archive, Arthur Zhao / Reiser Lab](https://github.com/artxz/eyemap-archive/tree/637b743100ed6ffd4c5f078fcec1cb85c1c5e081/docs/data/eyemap_mcns_f20240701).
The original bilateral map has been projected into the model eye frames
and colored by the affected field. See [source notices](../../THIRD_PARTY.md).
