# Which thermal inputs can reach a front flexor?

The [original gain statement](../../simplified_flight/thermosensory_probe.md)
uses 0.02 mV per contact, as does the isolated [historical chain](../../simplified_flight/thermal_escape_replay.py).
The signed point layout in the current [motor records](AMBIENT_LIVE_RESULT.md)
uses [0.275 mV per positive contact](../../reports/malecns_sign_diagnostic.json).
A bound on the former says little about the latter. Resolve the difference
on the cited path before changing the thermal receptor model.

Use the complete retained body rows, all seven VP2 afferents and the
previously named sequence 10736 → 11504 → 11455 → 10360 → 800539 → 810098.
Test both actual fast signs and the more permissive positive magnitude
on that sequence. Keep the graph intact. The question concerns a path
isolated from other excitation. A negative result cannot rule out
support from other paths or from coincident input.

## Before computing the comparison

First give each source its own unlimited train with the minimum allowed
gap and allow any relative phase. This upper limit can exclude single
links even without knowing the arista spike schedule. Then carry the
implied minimum interval through relays, because a reset and a bound
on the input limit the fastest subsequent spike. Record the first
unsupported edge with and without that restriction. Test in real
arithmetic under the recorded point recurrence. The sinusoidal or
graded transfer to unrelated visual neurons has no role in this bound.

Separately reuse both 350 ms untrained histories and actual emission
times. Reconstruct the ordinary rows from all their incoming events
before interpreting any cut. For each target of the named route,
separate arrivals from its identified predecessor(s) from the rest,
preserving multiplicities, refractory drops, original event order
and delay. Compare every recorded spike of these targets with the
reconstruction. Suppress only the predecessor input at one target at
a time while keeping other trains frozen, and also drive that target
only from its predecessor. For a silent cell, report the membrane peak
as well. No delay or gain can be chosen from the direction of a motor
response. A cut effect on the recorded boundary does not demonstrate
a complete feedforward chain, a closed-loop intervention or learning.

The extra left object 360278126 carries the annotation “outlier from
other TRN_VP2.” in the pinned node table. Retain it. The separate adult
[FAFB anatomy in Marin et al., Fig. 1F](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/)
also has three VP2 afferents on the right and four on the left.
Neither the count nor the label supplies that object's firing rate.

## Two distinct obstructions

[Exact supremum and earliest possible spike](../../simplified_flight/pulse_envelope.py) ·
[Path and matched spike records](../../simplified_flight/vp2_motor_route.py) ·
[Reproducible results](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/84622d5124b414b053320cf3873c6da93fd271b0/flight/point-motor-20261229)

### Why the bound works

Write A and B for the membrane and synaptic decay factors and C for
the contribution of the old trace to voltage. A unit arrival has
no effect on voltage until the following tick. At age d ≥ 1 its
unreset contribution is

    K(d) = C (Aᵈ − Bᵈ) / (A − B).

This sequence is positive and unimodal. Its successive difference
changes sign once since (B/A)ᵈ decreases. Among a finite number of
arrivals with required spacing s, close any larger gap by one tick.
If the younger age is before a maximizing age, increase it. Otherwise
decrease the older age. The neighboring gaps on the other side can
only widen, and the sum cannot decrease. Each such change reduces the span by one tick. Iterating gives an equally spaced train. For unlimited firing,
extend this train to younger positive ages when possible and to every
older allowed age. Taking the supremum over finite trains therefore
gives the maximum, for 1 ≤ d ≤ s, of

    C [Aᵈ/(1−Aˢ) − Bᵈ/(1−Bˢ)] / (A−B).

Including an infinite tail can be approached arbitrarily closely by
finite prefixes. The threshold test is strict. An upper limit equal
to the threshold therefore still excludes a crossing. The acute
source question permits independently chosen phases and no inhibition.
An excitatory source of any strength has minimum interval 23 ticks
in the ordinary circuit because readiness starts after 22 ticks with
zero trace and reset voltage.

For the earliest possible first crossing, let F(d,s) be the greatest
unit input attainable with ages 1 through d. Either the oldest event
is absent, or the remaining ages end at d−s. Thus

    F(d,s) = max(F(d−1,s), K(d) + F(d−s,s)),    F(d≤0,s) = 0.

Sum it with the positive jump amplitudes until the first strict crossing,
only if the supremum permits one. Adding refractory time gives a lower
limit on the next interspike interval. Carry this limit to the next
relay. The comparison treats the recorded binary coefficients as rationals,
with no threshold tolerance. It bounds the mathematical recurrence.
Reset correlations and interactions can make a train less effective.

### Numerical implications

The ordinary spacing gives a peak of 2.178699 per mV of trace jump at
phase 11. The old 82-contact limit of 3.735 mV used a conservative
22-tick spacing. At 23 ticks the old positive path still fails there.
The newer signed path can transmit along this link. It next encounters
a glutamatergic edge treated as inhibitory in this profile. That
sign is a hypothesis. The table deliberately gives every named edge
its positive magnitude to test whether changing signs alone could
make this isolated chain sufficient.

| Destination | Preceding contacts | Standalone peak mV | With inherited spacing mV | Fastest possible output, gap in ticks |
|---|---:|---:|---:|---:|
| VP2_adPN 10736 | 848 | 508.073 | 508.073 | ≥29 |
| LHPD5a1 11504 | 82 | 49.130 | 39.015 | ≥89 |
| MBON32 11455 | 196 | 117.432 | 31.263 | ≥67 |
| DNa02 10360 | 49 | 29.358 | 10.242 | ≥295 |
| IN03B019 800539 | 36 | 21.569 | 2.203 | impossible |
| Right flexor candidate 810098 | 10 | 5.991 | 0 | impossible |

The large values are upper limits of a free response without resets,
not predicted physiological voltage peaks. The threshold gap is 7 mV.
The inherited 295-tick interval excludes 800539 even when its link
could have passed with an independently supplied train. Even bypassing
this failure would leave the final ten-contact pair insufficient by
itself. Other inputs can both recruit 800539 and modulate the motor cell.

On the [visual-access question](VISUAL_CONTACT_ACCESS.md), the same
sharp argument tightens the exclusion for aMe12 alone from 151 to
159 of 206 KCγ-d. With all positive visual projection inputs the
exclusion rises from 19 to 25. For KCαβ-p the corresponding counts
are 129 and 76 of 129. These are outer limits from a specified
source population at rest, with all other sources silent.

### Replaying the actual signed rows

The input loader checked that every tested destination was a pure
point row outside the graded and externally driven sets. The six
rows recovered every target event on each 350 ms history. Each cut
recomputes one row using the same time-indexed inputs from every other
source. Counts show original → cut. Inhibitory links can increase the
count on removal. Counts alone cannot detect a timing change.

| Target | −12° | +12° | First changed tick − / + | Only the named input − / + |
|---|---|---|---|---|
| 10736 | 74 → 71 | 71 → 68 | 963 / 963 | 30 / 29 |
| 11504 | 24 → 3 | 23 → 6 | 1051 / 1051 | 24 / 23 |
| 11455 | 48 → 50 | 48 → 53 | 1146 / 1145 | 0 / 0 |
| 10360 | 0 → 0 | 0 → 0 | none | 0 / 0 |
| 800539 | 2 → 2 | 4 → 4 | none | 0 / 0 |
| 810098 | 0 → 0 | 0 → 0 | none | 0 / 0 |

DNa02 remained silent after removing all direct MBON32 11455 arrivals
to this row. IN03B019 fired without any DNa02 10360 event. A fixed
presynaptic cut cannot show what would happen after a recurrent
perturbation. Nor can a silent train exclude a subthreshold effect.

```sh
python -m simplified_flight.vp2_motor_route resources optic vp2_motor_route.json
```

## Next discrimination at DNa02

On both sides, split the same records by sign and transmitter.
A cut of all inhibitory arrivals tests whether the observed excitation
alone can recruit the cell. A positive envelope for glutamate, with
other signs unchanged, tests sensitivity to the uncertain assignment.
Do not adopt it. Measure the first voltage discrepancy and peak even
in the absence of a spike. Use the spontaneous activity and unilateral
fictive heat recordings of [Rayshubskiy et al., Fig. 5B](https://doi.org/10.7554/eLife.102230)
to distinguish a silent response, an offset and a lateralized contrast.
Use the whole 500 ms stimulus and the immediately preceding equal period
when available, without optimizing latency. The walking, optogenetic
trial and the tilted cockpit at 25 °C do not share inputs. No tonic
current or flight gain is to be inferred by matching their firing rates.
