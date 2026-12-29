# Could changing the lifetime alone recover the γ1 paired-pulse response?

The old contact update multiplies basal utilization by exp(−m) and
uses the same pool for both spikes. Extending the lifetime might
rescue the first response after a delay while leaving the second
pulse essentially unchanged relative to it. Test the whole family
before building another runtime.

[Yamada et al.](https://doi.org/10.1113/JP285745) Fig. 2C,D report
whole-cell EPSCs from MBON-γ1pedc under γ KC activation with focal
dopamine. The 3–4 min summaries and direction were seen before this test.
Use the one-minute points separately from the
[preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC10557778/),
after checking that its early summary and stimulus match.
Read both per-minute means and their SEM for each plotted post-pairing
time. Use the first two displayed times (3 and 4 min) as the primary
comparison. Later observations describe persistence within the same
animals. Keep the early, middle and late averages separate. Take no
covariance from the ordering of points without cell IDs.

The physical interval is 400 ms, four pairs every ten seconds after
a single reference pulse, one set per minute. Responses resume 150 s
after induction. Assume one common presynaptic event per flash on the
same contacts with equal nonnegative linear amplitude weights across
pulses, a stable impulse waveform and no extra activity or induction.
The modeled second amplitude is the isolated second response. This
requires valid subtraction of the first-pulse waveform. Keep any
reliance on the amplitude denominator explicit.

Use two envelopes. Monotonic recovery of an arbitrary bounded efficacy
limits the sum of its increments over disjoint within-pair intervals.
A positive mixture of exponential marks with bounded total deposition
also limits each increment separately. Keep the existing resource
dynamics and allow arbitrary individual lifetimes. Propagate uncertainty
in the mean product of normalized first amplitude and normalized PPR
using both reported SEMs and sample count. This is a necessary-condition
test for reproducing those sample summaries. SEM is not a bound on
population variability. No single-cell or population inference should
follow from a failure to reproduce the displayed moments. This assay
does not retune the rejected BAY+KC hypothesis or change contact weights.

## Result for the current 40 ms resource

[Vector reader](../../simplified_flight/yamada_pulses.py) ·
[Calculation](../../simplified_flight/pulse_recovery_bound.py) ·
[Extracted points and bounds](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/03cdea2d77a09279461af629b1253cd5c4c5c2a0/flight/paired-pulse-20261229)

Extending the lifetime alone fails. In fact, the first check below
allows any nondecreasing recovery of the depressed release probability.
It also covers a permanent reduction. It applies to the sample summaries
under the stated observer, with no assumption about joint ranks of cells.

### Reading the experiment

The [peer-reviewed manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC11068490/)
and the vector preprint agree on the 1 min γ KC plus dopamine protocol.
Across minutes 3 and 4 the extracted average first EPSC loss is 54.671%
and PPR increase is 91.414%, matching both reported means to the printed
precision. This is one experiment, not a replication across papers.
Use the separate time points of Fig. 2C, with six cells. Each response
was normalized by that cell's corresponding three-minute baseline.

Let X be the normalized first amplitude and Y the normalized paired-pulse
ratio. The first amplitude used for X must also be the denominator of
the within-minute PPR. Assume the measured second amplitude represents
the isolated second response after subtracting the reference waveform.
There may be different baseline amplitudes and ratios in each cell.
With sample SD used in the SEM, the sample average of XY satisfies

    mean(XY) ≥ mean(X) mean(Y) − (n−1) SEM(X) SEM(Y).

This is Cauchy–Schwarz for centered observations. It retains the most
adverse unknown covariance among the same n cells. For the conservative
reading, take both means at their lower stroke limits and both SEMs at
their upper limits, moving the scale ticks and caps independently. No
claim that the stroke range covers biological variability is intended.

### A bound across successive minutes

Write a contact's amplitude contribution as a fixed nonnegative weight
times efficacy F in [0,1] times resource R in [0,1]. The resource
recovers toward 1 with a 40 ms time constant. Even if every pulse fully
empties it, the next first response has R ≥ r = 1 − exp(−9.6/0.04).
The second pulse has R ≥ p = 1 − exp(−0.4/0.04). The basal efficacy
is the same before both pulses. Hence the three-minute baseline PPR
is at least p even if a first pulse had incomplete resources.

In units of the baseline first amplitude, the current second response
is therefore at least pXY. The next minute's first response must be
at least r times the current second response, because all four second
pulses precede that next set and F recovers monotonically. This argument
also works when the next first response is the isolated reference
within that next set. Thus a necessary condition is

    mean(X at next minute) ≥ r p mean(XY at this minute).

| Minute | X | Y | Lower mean XY incl. stroke | Upper next X incl. stroke | Minimum gap |
|---|---:|---:|---:|---:|---:|
| 3 | 0.422 | 1.809 | 0.643 | 0.519 | 0.124 |
| 4 | 0.485 | 2.019 | 0.737 | 0.528 | 0.209 |

Both positive gaps violate the condition. The same descriptive result
holds in all 14 consecutive comparisons through minute 17. The pairs
reuse the same animals and time points. Changing only the common
resource time T would require at least 0.214 s (rounded) from minute 4,
even using the weaker r ≥ p and allowing full depletion. This is a
necessary condition for the comparison, not an estimate or a new default.

### Separate within-pair check

For this calculation the first amplitude is averaged over the four
paired trials. With mean increment I in efficacy between first and
second pulses (weighted by contact strength), the increase in second
amplitude over first, normalized by baseline first amplitude, is at most
(I + 1 − r) / r. Thus the measured moments require

    I ≥ r [p mean(XY) − mean(X)] − (1 − r).

When F is monotone, its four increments on disjoint intervals sum to
at most 1. The upper bound 1/4 fails at the central readings but remains
compatible with the propagated stroke intervals. Do not use that weaker
bound alone for exclusion.

For the [existing deposition law](../../remote_work/hige_order_20261106/gamma1_universal_retention_bound.py),
allow any nonnegative mixture of time constants, distributing the same
mark mass. Take the full 60.3 s stimulation interval plus one tick for
writing from zero. Even continuous firing at every tick gives total
deposition at most M = (1 + τx/h) (gain/h) η (60.3 + h) = 12,120,320.1.
This is an optimistic mathematical envelope for the artificial drive,
not a conversion of the focal dopamine concentration.

For a mark m(t) = Σ cᵢ exp(−t/τᵢ), cᵢ ≥ 0 and Σ cᵢ ≤ M, concavity of
−x log x gives −t m′ ≤ m log(M/m). One can add missing mass with
exponential value zero before applying Jensen. For F = exp(−m),

    t F′ ≤ exp(−m) m log(M/m) ≤ (log M + 1) / e.

Here m exp(−m) ≤ 1/e and the positive part of −m log m is at most
1/e. Integrate from t to t + 0.4 with t ≥ 150 s. The increment is
at most 0.01696. The two observed lower limits including stroke
uncertainty are 0.18742 and 0.21838. This second check does not require
that all individual contacts share the same lifetime.

### Scope and next discriminant

Both checks allow heterogeneity of the contacts and weights. They
require stable recruitment with one event per pulse, the same relevant
sampled cells across the compared quantities, no hidden background
depletion, no new induction and linear isolated responses. Changes of
spike count, facilitation, waveform subtraction errors, nonlinear
postsynaptic currents, or a denominator from a different first response
can break that correspondence. The comparison does not determine
a calcium sensor, biochemical sign or dopamine concentration. Check
the untrained pulse response before changing any induction parameter.

```sh
python -m simplified_flight.yamada_pulses PMC10557778.2.pdf paired_probe.json
python -m simplified_flight.pulse_recovery_bound paired_probe.json passive_recovery.json
```

## Basal and ionic controls for the resource model

The source exposes a separate experiment before induction (Fig. 1B–D).
The direction of the changes and chart geometry are already known.
Use all three ordinary 1.5 Ca / 4 Mg series separately. For one spike per
flash the second-pulse resource is at least 1 − exp(−0.4/T). That is a
necessary condition for the untrained PPR even if the first spike empties
the resource. Also test the stronger condition with fixed basal utilization
and a matched first pulse.

Test an alternative in which every release probability in the activated
population of a given preparation is multiplied by the same factor in
changed saline, all probabilities stay in range, all first events have
full resources, the recovery constant of each contact is unchanged,
and recruitment and quantal size are unchanged. Allow heterogeneous
contacts and a different factor in each preparation. Then the ratio
of first amplitudes must equal the ratio of (1 − PPR). Check the two
ionic interventions and report mecamylamine separately as a control
that acts on postsynaptic receptors. Use the gray lines to pair
conditions within each panel. Do not assume that line order is an ID
across the two panels. Allow every one-to-one assignment of cells
between amplitude and PPR and propagate stroke ranges. Disagreement
addresses a literal model of these individual traces, not a formal
test of a population distribution. No marker or peak is used to fit
a parameter for the flight trial.
