# Where does the no-heat burst start?

[Preceding question](KC_LATERAL.md) · [Code](../../simplified_flight/antenna_ambient.py) ·
[All groups and trains](../../reports/antenna_ambient.json)

The 135 ms [point](GAMMA_SESSION.md) and [spatial](RETINAL_SLOPE.md)
recordings use the same 25 °C tonic arista hypothesis from rest. There
is no warming command. The stimulus gives each of the three right VP2
objects 37/3 Hz in isolation, and each of the four left VP2 objects
37/4 Hz. The measurement behind 37 Hz was an extracellular recording
in an Ir93a-null preparation. The allocation, synchrony and conversion
to a voltage increment are hypotheses. [Source and limitations](../../simplified_flight/thermosensory_probe.md).

## Conditional result

The circuit contains 7,942 bodies selected by anatomical annotations,
1,364,594 incoming pairs (1,157,054 internal) and 6,046,717 incoming
contacts. No selection used observed spikes. Outside point trains are
the recorded emissions or silence. The ordinary APL or both spatial
arbors retain the inputs and outputs appropriate to each condition.
No internal spike is prescribed. Both intact replays agree with every
spike ID and tick (8,088 point and 19,056 spatial), and all 5,400
teacher voltages. Graded APL has no point emissions.

| APL | Physical VP2 increment | Outside trains | ALPN spikes | KCγ spikes | PPL101 per cell |
|---|---|---|---:|---:|---:|
| point | on | recorded | 2162 | 2230 | 8 |
| point | off | recorded | 11 | 1 | 0 |
| point | on | silent | 2491 | 3970 | 9 |
| spatial | on | recorded | 2221 | 6307 | 11 |
| spatial | off | recorded | 13 | 5 | 0 |
| spatial | on | silent | 2536 | 6730 | 11 |

VP2 alone suffices for early PPL spikes on these anatomical rows.
The intact exterior alone, even with the recorded response to VP2,
does not. Removing the stimulus first drops three simultaneous right
VP2 spikes at tick 789. Without the exterior, the first difference
is an added spike of 18959 at tick 878. For example, the first point
γ spike occurs at tick 996 in either case, but the first cell changes
from 58013 to 87660. This reinforces the need to compare the identities.

These interventions hold the rest of the animal fixed or silent.
They do not establish the same response after a closed-loop
whole-animal intervention or a property of real thermoreceptors.
With neither drive nor boundary input, rest and empty queues give
zero spikes by direct induction on these equations.

Run `python -m simplified_flight.antenna_ambient stash graph.zip apl.npz`
with the [three episode archives](../../tools/publish/local_session_20261229.json),
[graph release](https://github.com/TryDotAtwo/mukha/releases/tag/data-2026-09-27)
and joint projection.

## Which aspect of the drive is necessary?

In each intact history there are 14 right and 13 left VP2 spikes.
The first right triple occurs at 78.9 ms. Before changing any model,
separate initiation from amplification by returning signals on VP2.
Keep the recorded exterior and the same tonic increment but suppress
all synaptic current onto the seven VP2 **somatic point equations**.
This tests isolation, without implementing actual terminal modulation.
A decrease in VP2 spikes without loss of downstream PPL recruitment
would exclude afferent re-excitation as the sole source. Then, with a
silent exterior, transmit only the first naturally generated simultaneous
wave from the isolated afferents. This is a sufficiency test for that
wave on the restricted anatomy, with neither later VP2 arrivals nor
induced external feedback. Use the same APL cases and stop time.
For each afferent and its unaltered contact counts, also bound the
largest ordinary postsynaptic response to just one spike from rest,
before a threshold reset. This distinguishes a single-input threshold
from dependence on exact synchrony at the first relay. It does not
measure the unitary response in vivo.

### Re-excitation is not required for the burst

[Isolation assay](../../simplified_flight/antenna_isolation.py) ·
[Results](../../reports/antenna_isolation.json)

With the isolated somatic equations the three right afferents emit
at tick 789 and the four left ones at tick 1059, once each instead
of 27 spikes in total. In the first-wave arm the left spikes are
recorded as somatic spikes only and never enter the delay ring.
Every ordinary replacement is confined to this diagnostic.

| APL | VP2 transmitted | Exterior | ALPN spikes | γ spikes | PPL101 per cell |
|---|---:|---|---:|---:|---:|
| point | 7 | recorded | 2120 | 2328 | 8 |
| spatial | 7 | recorded | 2190 | 6272 | 11 |
| point | first 3 | silent | 2462 | 3932 | 9 |
| spatial | first 3 | silent | 2515 | 6712 | 11 |

There is thus a burst from just the right triple on the selected rows.
The result does not require repeated firing by the afferents. It does
not yet imply a burst from one afferent. Keeping feedback as a
sensitivity is important. [Anatomical input](https://reiserlab.org/celltype-explorer-drosophila-male-cns/types/TRN_VP2.html)
and [central terminal calcium](https://www.nature.com/articles/s41467-021-22322-w#Fig3)
alone do not distinguish terminal modulation from a change in peripheral
spike generation.

For a single positive point event from rest, the maximum of
C (A^d−B^d)/(A−B) occurs at one of the integers around
log(log B / log A) / log(A / B). Here it is at d=92 ticks.
At the signed fast gain, 162 contacts suffice to cross the 7 mV
gap. All three right VP2s have a suprathreshold isolated pair to
VP2_l2PN (14419), with 240, 217 and 222 contacts. Their unreset
peaks would be 10.39, 9.40 and 9.61 mV respectively. These are
computed peaks of the free response, not measurements. Two of four
left objects individually cross for VP2_adPN (10736).

Run `python -m simplified_flight.antenna_isolation stash graph.zip apl.npz`.

### Distinguish synchrony from single-spike recruitment

For each member of the actual first wave, let only that spike reach the
same otherwise silent circuit with isolated afferents. Use the exact
same first emission tick and remaining interval. Keep PPL onset and
count, all active populations and first-relay spikes. If individual
spikes can elicit both PPL responses, an explanation requiring a
coincident triple is untenable for those conditions. If not, preserve
the distinction between synchrony and the total number of inputs.
Report the result under each APL hypothesis. No stimulus is selected
for a subsequent flight based on its success in this intervention.

### Singletons reached the first relay only

[Computation](../../simplified_flight/antenna_single.py) ·
[Single-spike outcomes](../../reports/antenna_single.json)

Each of the three right sources excited 14419 once, at ticks 838,
844 and 843 in source order 70171, 514687, 514688. The observed lags
from arrival at 807 are exactly 31, 37 and 36 ticks. The first
two cases recruited seven local AL cells each and the third none.
No KC or PPL fired. Both APL modes agree. This rejects a single-spike
explanation for **those singletons over this interval**. The three
together could differ because of count, timing, or both.
Reproduce with `python -m simplified_flight.antenna_single stash graph.zip apl.npz`.

An important physiological distinction applies here.
[14419 is VP2_l2PN_R](https://www.virtualflybrain.org/term/FBbt_00049730/).
[Marin et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/)
list VP2 l2PN as unPN-4, VT046265. The candidate corresponding to the
[Liu & Wilson warm-PN](https://pmc.ncbi.nlm.nih.gov/articles/PMC5488797/)
recorded with R95C02 is VP5+VP2 l2PN. The reported effect of disinhibition
in the latter preparation is not an offset to apply to 14419.

### Prespecified same-event timing control

Keep the three identities and one spike each with the exterior silent.
Fix the last release at the original tick 789 and the final readout at
the original end of tick 1349. Distribute the other two earlier, at
the nearest ticks to one and two periods of the aggregate 37 Hz probe.
This is a regular spacing control for the existing input hypothesis,
not an observed phase law. Include every assignment of the three
identities to these distinct times. They are six permutations, not six
animals or a fit. All inputs have the same eventual impulse areas,
but different ages at readout. Preserve the actual delay and synaptic
filters. Compare spike counts in ALPN, KCγ and PPL101, the first
projection relay and the first teacher event to the existing synchronous
result. With no active external input to either APL arbor, both APL
implementations have the same zero solution and the second run is
unnecessary. Otherwise compute the spatial condition as well.

If staggered inputs also recruit both teachers, exact synchrony is
not required in the tested case. If none recruit them, timing at the
same count changes recruitment. If cell order matters, keep that
dependence and do not select a favorable ordering.

### Timing determines whether the signal reaches the teachers in this comparison

[Calculation](../../simplified_flight/antenna_timing.py) ·
[Six orders](../../reports/antenna_timing.json)

The staggered emissions occurred at ticks 248, 519 and 789. Their
arrivals were at 266, 537 and 807. Over 99.998% of each free
exponential trace area lies before the end, including the latest
release (the same time as all three synchronous releases). This
quantity excludes resetting, refractoriness and recurrent inputs.

| Three right VP2 events, same identities and latest time | ALPN spikes | γ spikes | PPL101 spikes, both cells |
|---|---:|---:|---:|
| simultaneous, point APL | 2,462 | 3,932 | 18 |
| simultaneous, spatial APL | 2,515 | 6,712 | 22 |
| at the aggregate period, every order | 5 | 0 | 0 |

All six orders produced 13–20 ALLN spikes. There was no input with
nonzero point weight to either APL in any staggered history, so the
initial zero states, queues and zero release are invariant by induction.
The spatial result follows without another numerical run.

The aggregate firing rate alone does **not** determine early recruitment.
This experiment shows sensitivity to timing, not a way to calibrate the
timing from the desired outcome. It does not identify the actual phase
statistics in the animal. Both timing interventions keep all exterior
inputs silent and remove the sensory return current. They do not
predict the effect of changing VP2 timing during embodied flight.
No phase convention has been adopted as a new biological default.

Run `python -m simplified_flight.antenna_timing stash graph.zip apl.npz`.
