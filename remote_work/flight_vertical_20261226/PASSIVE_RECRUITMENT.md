# Passive recruitment of the right tibial flexors

## Choice before extracting individual voltages

The [motor assignment](FAST_FLEXOR.md) and [spike accessibility test](AFFERENT.md)
leave a different question open. An anatomically real response can be
subthreshold. Is the voltage contribution of a candidate direct sensory
projection large enough to account for it? This check spends no new
whole-animal trajectory and has no fitted spike-to-force scale.

Use [Azevedo et al., eLife 2020](https://doi.org/10.7554/eLife.56754),
Fig. 6C, neutral probe offset and passive extension of the right tibia.
Keep all three central ramp speeds (nominally 41, 82 and 123°/s), plus
the opposite direction. Exclude the separate steps and disconnected
symbols. The authors already report the largest response in slow cells.
The comparison is with a published curve, not blind validation.
Keep vector paths distinct from animals, especially if the [author
code](https://github.com/tony-azevedo/FlyAnalysis/blob/c68159f1f7a4ecc957c708ae8411fd2550482f63/Records/Azevedo_2020_Records/Script_showSensoryFeedbackPeaksVsSpeedAndPosition.m#L188-L220)
and legend disagree on counts. Report any discrepancy and retain the
drawn observations without resolving identities by rank.

Use the staged incoming rows and the current signed no_current profile.
Compare the ordinary optional right knee source alone, its entire local
named four-type panel from the previous test, every ipsilateral
ProLN chordotonal candidate, then even the entire right ProLN input.
Record the effect of uncertain signs separately by allowing every
contact the full magnitude of the declared profile. Give each of
these routes every possible emission schedule at the point refractory
spacing, including arbitrary prior time. Keep all other inputs fixed.
Take the best direct response over **all** right primary and accessory
flexors without selecting a motor unit by outcome.

Compare the most generous numerical span with each drawn peak and
with the class mean of the drawn paths. Allow half a stroke on each
voltage path and axis tick. For a class-wide descriptive failure require
even the smallest peak magnitude after that allowance to exceed the
largest model span. Count changes on removing any one path separately.
A surviving interval never establishes realizability or unit identity.
Only use this calculation for the subthreshold direct component,
without target resets. It cannot exclude an indirect circuit, a
change of tonic background, a different somatic observer, an active
spike response or another biological mechanism. Do not change parameters
or choose a knee gain from this figure.

## Direct result

[Published vector observations](../../simplified_flight/azevedo_psp.py) ·
[Route calculation](../../simplified_flight/passive_recruitment.py) ·
[All incident weights, observations and contrasts](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/d413a09566af06870368b8ab1ee412053e1d2e02/flight/passive-recruitment-20261229)

For the [ordinary point update](../../simplified_flight/live_signed_point.py)
an arrival of one synaptic unit first affects voltage one tick later.
At lag k ≥ 1 its contribution is
h(k) = C (Aᵏ − Bᵏ)/(A − B). The finite difference of h changes sign
once. For a fixed number of pulses, any interior gap longer than the
allowed minimum d can be closed without losing amplitude. If the
younger edge of the gap is on the rising part, increase all younger
lags by one. Otherwise decrease all older lags by one. Repeat until
packed. Extending that train to every positive lag in its residue
class only increases the sum. Thus its supremum is

    max over j = 1,…,d of C/(A−B) [ Aʲ/(1−Aᵈ) − Bʲ/(1−Bᵈ) ].

A spike clears voltage and synaptic state. The first eligible tick
cannot fire from reset in this step order, so d = 22 + 1. At 0.1 ms
per tick the maximum occurs at residue 11 and equals 2.178699
per unit (rounded up). Evaluate at exact rational values of the
binary64 constants. This describes the linear recurrence in real
arithmetic, without an implementation round-off guarantee. The common
delay translates a train. Summing absolute edge weights times the
supremum bounds the whole span of the contribution, including removal
of tonic inhibition. A change between two times or relative to a
baseline average cannot exceed that span.

| Allowed source set | Number | Largest direct span (mV) | Recipient |
|---|---:|---:|---:|
| Optional 913052 | 1 | 1.199 | 810098 |
| Named afferents | 8 | 6.591 | 1050091581 |
| Annotated right ProLN chordotonal | 13 | 6.591 | 1050091581 |
| All right ProLN | 484 | 7.190 | 1050091581 |

Upper limits round outward. The maxima stay the same if every contact
is given magnitude 0.275 in the signed model. The sole direct link of
913052 into the flexor pool contains two contacts. In the named and
chordotonal sets only 810098 among the five main units receives direct
input, again two contacts. 1050091581 belongs to the accessory pool.

At nominal −123°/s (extension), the raster-independent vector readings
give the following descriptive results. Enclosures include half a stroke
on the observed polyline and on each endpoint of the vertical scale.

| Type | Paths / legend n | Drawn mean (mV) | Enclosure | Paths above single source | Above whole nerve |
|---|---:|---:|---:|---:|---:|
| Fast | 7 / 7 | 2.165 | [1.940, 2.391] | 6 | 0 |
| Intermediate | 10 / 7 | 3.049 | [2.824, 3.274] | 10 | 0 |
| Slow | 10 / 9 | 8.580 | [8.352, 8.811] | 10 | 8 |

The optional single direct link falls below **all** drawn intermediate
and slow responses at this speed. In fast cells one path overlaps the
bound. The most generous direct span is below the slow drawn mean but
fails the all-path exclusion test. In particular the slow cell is
tonically active. This is a comparison of a passive component with a
somatic observation. It does not show a failure of the complete network.

The ten connected paths in each of the last two panels have distinct
central ordinates. The path count conflicts with the caption. Conditional
on selecting any seven intermediate and nine slow paths, the mean
enclosures become [2.445, 3.717] and [8.039, 9.377] mV by averaging the
smallest lower or largest upper ordinates. These are observational
bounds, not confidence intervals. The [raw data](https://doi.org/10.5061/dryad.76hdr7stb)
require authenticated access. Resolve the plotted population from
trial IDs before an animal-level fit. No drawn path was dropped.

Use the [indexed PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC7347388.1/PMC7347388.1.pdf)
from Azevedo et al. (CC BY 4.0). Run with PyMuPDF and the staged graph.

```sh
python -m simplified_flight.azevedo_psp azevedo20.pdf > azevedo_psp.json
python -m simplified_flight.passive_recruitment resources azevedo_psp.json passive_recruitment.json
```

## Next discriminating check

A single direct source only reached one main candidate. Test whether
allowing one intervening point neuron changes the subthreshold envelope
of the primary or accessory pool **from quiescence**, without treating
the displayed PSPs as motor weights. Keep the first three source sets,
all chemical contacts and the signed profile. Derive the earliest possible
first spike and shortest recovery for each possible relay under the same
arbitrary trains. Report facilitatory and inhibitory contributions separately.
Retain all pathways and identify relays needed for the bound to span the
drawn means even at the lower edge of the reading interval. If the upper
bound permits the observation, do not claim it is attainable. No tonic
background, spike-to-muscle gain, or feedback circuit is calibrated here.

## Bounds with one intervening neuron

[Relay analysis](../../simplified_flight/flexor_relays.py) ·
[Paths and recovery times](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/21f543736a4fffaccbd8720f25a6fbcb525f2b91/flight/flexor-relays-20261229)

At each available age k the largest passive contribution includes the
new lag h(k) plus the optimum through k−d or skips the new lag. Use all
positive input and allow inhibition to vanish. Starting at rest, if
the resulting maximum never exceeds 7 mV a relay remains silent.
Otherwise the first possible age sets a lower bound on the next
interval by adding the 22 refractory ticks. Evaluate the packed sum
again at that new spacing. Treat each relay phase independently.
Neither the optimum nor the timing of one cell is assumed realizable
simultaneously with the others.

| Source set | Relays not excluded / linked | Largest positive primary span | Largest positive accessory span |
|---|---:|---:|---:|
| 913052 | 0 / 23 | 1.199 mV | 0 mV |
| Eight named | 6 / 54 | 3.006 mV | 10.639 mV |
| Thirteen chordotonal | 5 / 52 | 3.006 mV | 10.639 mV |

The sets overlap. A named SNpp41 (905407) has subclass leg, outside
the explicitly labelled chordotonal set. With either expanded input
the only primary cell able to span the low edge of the fast mean at
−123°/s is 810098. Its extra allowed drive comes from 904286 (IN21A022).
This relay receives 35, 30, 16 and 5 contacts from 816782, 817245,
905668 and 933556 respectively. All four are SNpp39. At 0.1 ms per
tick the earliest relay emission is 74 ticks after a sensory emission.
Its effect on a primary cell first becomes possible after another
18+1 ticks, or **9.3 ms total**. Relay emissions are at least 78
ticks apart in this isolated model. 904286 is also necessary to
span the slow drawn mean at 1050091581 in the accessory pool.
Cell-specific functional identities, other pathways, background
activity and natural timing are unresolved.

```sh
python -m simplified_flight.flexor_relays resources passive_recruitment.json flexor_relays.json
```

### A constructive test

Use the same chordotonal sources with a single shared schedule, first
emission at tick 1 and then the minimum reset-allowed period. This
unphysiologically permissive input is a test of implementation and
capacity only. Limit the readout to the [fastest ordinary experimental
ramp](https://github.com/tony-azevedo/FlyAnalysis/blob/c68159f1f7a4ecc957c708ae8411fd2550482f63/Records/Azevedo_2020_Records/Plot_ExampleRampsForFigures.m#L41-L65)
window of 10/150 s in the command units. Use the retained primary
candidate and compare its peak from rest to the drawn fast mean.
Remove the required relay output alone, then the direct source input
alone. Keep all other events fixed. If the intact response crosses
the measurement scale, report the schedule and first contributing
time. A failure would leave other schedules open. No firing frequency
or force scale is to be chosen to match the target.

### Shared schedule result

[LivePoint corridor](../../simplified_flight/flexor_common_ramp.py) ·
[Tick records and paired cuts](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/af985202eb845bfc17d8b3962102bdd1ba51c725/flight/flexor-common-20261229)

The 13 source trains in this stress test each contain 29 simultaneous
population volleys. No extra input is applied to a relay or motor
neuron. The isolated projection uses the same incoming point update,
threshold, refractory reset and delay as the ordinary runtime.
It includes the published direct and one-intermediate rows for the
one eligible primary target. It omits longer and recurrent paths.

| Input to 810098 | Max ΔV within the command (mV) | First departure from intact (tick) |
|---|---:|---:|
| Both paths | 2.568 | – |
| Cut 904286 output to 810098 | 1.135 | 94 |
| Cut direct sensory input to 810098 | 1.433 | 20 |

The relay fired at 75, 167, 259, 351, 443, 535 and 627 in all three
arms. No other retained relay fired. The changes in the cuts start
exactly 19 ticks after the first relevant emission. The target did
not spike. All maxima are at the last observed tick 666. There is
no conclusion about the time or size of a later peak.

This establishes a realizable **model voltage scale** for a common
pulse history. Intact voltage exceeds the drawn fast mean and both
cuts fall below its reading interval. The maximal common train is
imposed even on afferents whose preferred direction is unknown.
Neither real coactivation at this frequency, fast-unit identity,
nor muscle force follows. The next deciding measurement is whether
right T1 SNpp39 inputs fire sufficiently together during the same
passive movement to recruit IN21A022. Concurrent sensory, relay and
muscle-unit recordings would also separate tonic recruitment from
a response starting at rest.

```sh
python -m simplified_flight.flexor_common_ramp passive_recruitment.json flexor_relays.json flexor_common.json
```
