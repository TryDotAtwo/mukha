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

## What initiates the first γ spike?

[Calculation](../../simplified_flight/kc_external.py) ·
[All contributing bodies](../../reports/kc_external.json)

Removing fast positive KC→γ on 513,775 contacts in 311,707 pairs left
352 γ cells firing 531 spikes (point) and 1,270 firing 3,040 (spatial).
Both PPL101 cells still fired 6 or 10 times, respectively. Other KC
classes account for little of the remaining count difference in this
direct intervention. Their direct effects on PPL and other feedback
paths are still present.

The first γ spike also preceded any KC spike that could have caused it.
For an arrival of strength w at a and threshold test at t, set d=t−a.
Before any reset, its contribution is zero for d≤0, otherwise
w C (A^d−B^d)/(A−B). The arrival enters g at a and V at a+1.
The first analysis used d−1 and missed 0.115 and 0.174 mV.
Only the attribution was corrected, using each original simulated
pre-reset voltage and the unchanged prefix before divergence. The
signed sums now recover both voltages within 4.6×10⁻¹⁴ mV.

| APL | t (0.1 ms) | first γ | VM6_adPN | DL1_adPN | APL | total depolarization |
|---|---:|---:|---:|---:|---:|---:|
| point | 996 | 58013 | 3.2341 | 1.8321 | −1.5178 | 7.0024 |
| spatial | 987 | 58013 | 2.8028 | 1.5199 | −0.00145 | 7.0567 |

Contributions in mV. Totals include all other sources. A threshold
crossing is not evidence that either PN encodes a cockpit feature.
The point hypothesis has a uniform fast weight magnitude of 0.275 mV
per contact in the signed trace, not the earlier 0.02 mV bound.

[Repeat the full calculation](../../simplified_flight/kc_external.py)
with `python -m simplified_flight.kc_external stash graph.zip apl.npz`.

## Incoming history before the first KC

Trace all ordinary point ancestors of that threshold in the point branch.
Use the complete signed event history, including previous spikes and
resets. Identify whether the ambient VP2 drive alone reproduces those
events when other emitters are held silent, and whether a secondary
driver is required on the same rows when VP2 drive is removed. Test
whether any external nonzero event is actually needed in the observed
prefix before interpreting a reduced calculation. Treat a path from
the recorded afferents and a counterfactual on the entire graph as
different claims. The spatial APL has continuous input and is outside
this point ancestry argument.

Additional context from [Barnstedt et al., S3E–F](https://pmc.ncbi.nlm.nih.gov/articles/PMC4819445/)
includes a lack of a measurable KC calcium response to local lobe ACh.
[Liu et al., Fig. 3](https://elifesciences.org/articles/13238#fig3)
report dye coupling. Neither fixes a rapid chemical γ→γ conductance or
an edge-specific electrical current. The fast path remains a hypothesis.

### Recorded point ancestry and the reduced circuit

[Point ancestry](../../simplified_flight/kc_ancestry.py) ·
[Event set](../../reports/kc_ancestry.json)

Starting at tick 996 we followed every earlier active point input in
the published rows whose arrival could already have reached voltage.
All earlier spikes of a required source are included, retaining both
signs and possible dependencies through refractory resets. This is
an overestimate, including some ineffective arrivals. Graded inputs
are not reconstructed.

Among 182 bodies there are 247 demanded events. Adding all seven
thermosensory VP2 bodies brings the reduced circuit to 186 bodies.
Driven only by the same 25 °C probe, the circuit reproduced the first
γ spike at tick 996 with the same pre-reset voltage. **123 of the 247
demanded event comparisons differ**, starting with Pm4 at tick 628.
No drive produced zero spikes. Thus matching the endpoint in a selected
subnetwork does not reconstruct the upstream history. Use
`python -m simplified_flight.kc_ancestry stash graph.zip`.

## Separate ambient VP2 and external input on anatomical rows

Use a partition independent of firing. Include all annotated ALPN,
ALLN, ALIN, ALON, olfactory, hygrosensory and thermosensory cells plus
all KCs, both APLs and both PPL101s. In each APL configuration check the
intact 135 ms replay against every event on these rows and the teacher
voltage samples. Compare keeping the recorded external point trains
while removing only the direct thermal increment with keeping the
thermal increment and silencing all external point trains. With
neither input the zero solution follows by induction from rest. The
thermal probe stays at the original 25 °C, with the same physical
mapping, feedback and repeated spikes. No altered contact weights.

Report the first differing event, active cells, first spike and counts
per population, and both teacher trains. Test whether ambient stimulation
alone reproduces the first KC and how much activity remains with the probe
removed. Recorded external trains may contain feedback to prior VP2
drive, so sufficiency on the restricted anatomy and necessity on the
whole graph are separate questions.
