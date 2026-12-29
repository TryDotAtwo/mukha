# Does fast lateral excitation account for early γ activity?

[Manoim et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/)
report lateral axonal cholinergic modulation through mAChR-B.
[Our coarse ROI assignment](../../reports/malecns_kc_lateral_contact_rois.json)
places 413,441 of 507,343 γ→γ contacts in gL(L/R). The sign model
currently delivers one fast point current per excitatory contact there.
A cholinergic annotation does not identify the contribution of this
specific fast channel at an axon. Muscarinic modulation can coexist
with an ionotropic current.

## Prospective intervention

Reuse exactly the two [135 ms histories](TEACHER_BACKGROUND.md). Close
the recurrent dynamics of all Kenyon cells, both APLs and the two PPL101
cells. Keep every outside point train unchanged, including the activities
of MBONs. Check all internal spike IDs and times and both teacher voltages
against the archived originals before interpreting any intervention. Local
KC→MBON release is outside these target rows.

Suppress only the fast **positive** contribution of γ→γ contacts in the
broad gL ROIs. Preserve other contacts in a mixed pair. Compare with the
limit removing the fast positive component on all γ→γ contacts. If
the latter leaves activity, inspect the direct dependency on other
KC classes rather than fitting a gain. Keep the original graph and
contact counts. No added inhibitory current. Follow the normal APL
branch including feedback from changed KCs, delayed release, inhibition,
reset and loss during refractoriness. Read the first changed internal
spike, active fractions, population spike totals and both teacher trains.
A reduction in both PPL101 cells in the gL condition under both APL
modes would point to this transfer as a shared dependency. An unchanged
teacher output directs attention upstream or to another connection.

The perturbation asks about the existing fast path. It is not a
replacement model of mAChR-B or a result on learning. External feedback
is held fixed after the first divergence. These histories share a starting
pose and cannot test a different visual angle or an independent fly.

## Results

[Recurrent replay](../../simplified_flight/kc_lateral.py) ·
[Counts and event times](../../reports/kc_lateral.json)

All 3,427 point and 14,311 spatial internal spike events matched by body
and tick. Both PPL101 cells matched the archive at all 1,350 voltage
samples per configuration. The two spatial APLs emit graded release rather
than spikes. The full 1,153,845 KC→KC contact inventory reconciled to
the graph. Of the 270,148 pairs affected by gL removal, 28,467 kept a
nonzero contribution from outside the ROI.

| APL | fast positive component withheld | active γ of 1,557 | γ spikes | αβ spikes | PPL101 11327 / 11900 |
|---|---|---:|---:|---:|---:|
| point | none | 1132 | 2230 | 1135 | 8 / 8 |
| point | γ→γ in gL | 382 | 576 | 1342 | 6 / 6 |
| point | all γ→γ | 356 | 539 | 1381 | 6 / 6 |
| spatial | none | 1557 | 6307 | 5403 | 11 / 11 |
| spatial | γ→γ in gL | 1334 | 3627 | 5406 | 10 / 10 |
| spatial | all γ→γ | 1280 | 3112 | 5408 | 10 / 10 |

The first affected events are missing spikes of 63508 at tick 1023
(point) and 138335 at 1010 (spatial). The first γ cell is always
58013 at 996 or 987 respectively. Excitation within γ amplifies the
burst. Its removal does not silence either teacher. In the point model
αβ recruitment **increases**, so one cannot infer this result by
subtracting a fixed number of teacher arrivals. No biological weight
was chosen.

Next separate direct recruitment by other KCs from recruitment by
external sources. Withhold all fast positive KC→γ input, keeping
KC→other, APL feedback and every other pathway. If γ spiking persists,
identify the strongest signed contributors up to the first γ spike
by its linear subthreshold response. A source contributing before the
first KC spike cannot have been driven by a previous KC spike in that
episode. Held external events after divergence remain conditional.

From the root with the inputs in [the preceding analysis](TEACHER_BACKGROUND.md)
and the published spatial APL mapping used by the joint episode, run

```sh
python -m simplified_flight.kc_lateral stash graph.zip apl.npz point spatial
```
