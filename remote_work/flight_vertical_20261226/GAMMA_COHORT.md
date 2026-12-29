# Repeated measures at the actual γ1 readout

The [previous calculation](TEACHER_BACKGROUND.md) used pre-training
backgrounds. This analysis uses only the separately recorded PPL1-γ1pedc
and MBON-γ1pedc>α/β cohorts at the matched stages of [Huang et al.
Fig. 3](https://www.nature.com/articles/s41586-024-07819-w/figures/3).
Directions, panel summary statistics, file names and workbook headers
are known. This is a prespecified numerical reconstruction for a future
test of a different model, not a blind replication. The publication
uses these data to constrain its own model. Do not treat a fit of that
model to the same data as independent validation.

## Predictions and estimand

A passive store claimed to sustain a selective response must be read
with the same induction, background definition and CS exposures.
The [current γ1 law](LOCAL_EXPRESSION.md) is already excluded as a
directly readable local store at ten seconds under the identical-input
contrast. The null reference for a *readout* with no differential
change is zero. It is not a simulation of olfactory conditioning.
Other circuit states, different presynaptic histories, intrinsic
plasticity and passage of time could change these voltages independently
of local release. The [known direction](https://doi.org/10.1038/s41586-024-07819-w)
suggests a negative MBON contrast at five minutes and a weaker one
at one hour. Do not impose a sign on the PPL contrast.

Use MATLAB one-based peak positions and the recorded 1 kHz clocks in
[Figure3.zip](https://zenodo.org/records/10998457). As for the verified
pretraining baselines, subtract 1 before assigning peaks to half-open
five-second windows. For each animal, presentation and stage use
response R = (spikes at 5–10 s minus spikes at 0–5 s) / 5 seconds.
Do not shift detection windows based on agreement with a result. Ignore
the last five seconds. Preserve both uncorrected rates separately.
Use the CS labels in each file and match only within the panel and fly.
An equal number in the other panel is not evidence of the same animal.

Compare all background columns to Extended Data 5f and 6g. Also
compare the two responses and bias of each animal to the [Fig. 3
workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM8_ESM.xlsx).
Report maximum absolute differences and any disagreement in the nearest
integer count. Do not choose an alternate window or pairing to reduce
a discrepancy. Classify discrepancies before using the corresponding
material as a target.

B(stage) = (R+ − R−) at stage minus the same difference at Pre.
Report the mean, between-fly SEM, positive/negative/tied numbers and the
range of means omitting each fly once. Also report paired recovery
B(1 hr) − B(5 min), response changes for the two CS roles separately
and the analogous background contrast. As a timing sensitivity, move
the internal boundary by one recorded frame in each direction, keeping
the nominal rates in the same units and the outer endpoints fixed.
No threshold or p-value will be selected from these data.

Mid follows the first three training bouts by five minutes. The second
three begin five minutes after that imaging bout. The final two probes
are at five minutes and one hour from the end of training. Two odours
are each presented once per test bout for five seconds separated by
120 seconds. Preserve the exposure to the preceding tests. This is not
an untouched first probe at each delay. An observed bias cannot by
itself identify a dopamine concentration per spike, a synaptic time
constant, a ten-second control skill or a visual-motor memory.

A label issue is already visible in the headers. The third post-role
column for the MBON bias is headed `6x` where the underlying two response
blocks say `5min`. Test whether that column equals the bias computed
from the paired labelled 5min rates for every fly before identifying
it with the third imaging bout. Preserve the literal header.

## Discrepancy before adopting a biological target

The original [five-second analysis](../../simplified_flight/gamma_cohort.py)
at 95902eb13c95c83ce53fb0b04e0f9b25f9b76ad6 reproduced all 192 background
values exactly. Of the nominal five-second responses, 90 of 96 PPL101
and 94 of 96 MBON11 values disagreed with the nearest integer count.
All 72 post-Pre biases disagreed by the same criterion. The largest
absolute response differences were 3.733 and 11.133 Hz. This rejects
the interpretation that those background columns were subtracted
directly from the on rates to obtain the Fig. 3 responses. All workbook
biases exactly equal the contrast calculated from the workbook rates,
including the column actually headed `6x`. Keep this original outcome.

### Secondary identification question

At the fixed five-second on window, the implied background, on rate
minus published evoked response, lies on the 1/3 Hz lattice for all
192 presentations to within the exported precision. Swapping the roles
of the windows does not explain the values. For 147 presentations,
adding the published five-second background to the response does not
give a rate on that lattice. A duration of three seconds is the
shortest common whole-second count explanation for the implied
background. This does not yet specify the location, prove that the
subtraction was used or exclude more complex operators.

Test the immediate pre-odour three seconds [2,5) against **every**
published rate using the same spike convention. A single discrepancy
rejects this explanation. For identifiability, report the intersection
of all possible contiguous, equal, whole-frame, pre-odour intervals
realizing the required implied rate for every presentation. Derive
candidate lengths using the least common multiple of the reduced rate
denominators together with the 1 kHz clock and five-second preperiod.
Compute possible starts by intersecting the constraints from consecutive
ordered peaks. Do not choose a best-fit window if the intersection is
empty. If it is not unique, retain the ambiguity. Compare empirical
targets with and without the change to the baseline and preserve the
original check. This secondary result will describe a compatible
observation operator, not an independently specified validation.

### Identified observation and descriptive target

[Inverse calculation](../../simplified_flight/gamma_background_inverse.py) ·
[Numbers](../../reports/gamma_cohort.json) ·
[Original and secondary results](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/3b0324863ebc17a10f06219426d0b3e1a08bc801/flight/assembly-and-observer-20261229)

**Only [2,5) seconds** works for every trial in the specified class of
pre-odour windows. R = N[5,10)/5 − N[2,5)/3 reproduces all 192 rates
within 4.27 × 10⁻¹⁴ Hz. All reported biases equal those calculated
from the workbook rates, including `6x` at the third stage in MBON11.
By contrast, the Extended Data background still uses the first five
seconds. The sliding windows for a plotted time course are a third
object. This identification used the exported responses and the
detected times. It is not evidence of the authors' actual code and
does not uniquely identify a nonlinear or noncontiguous estimator.

For an implied background frequency b in spikes per second, a candidate
duration L in ms requires bL/1000 to be integral. The reduced denominator
of b cannot exceed 5000. Distinct possible rates are separated by at
least 1/5000² Hz. Resolve the exported number within half that distance
and require simultaneous compatibility for all trials. The least common
multiple of all reduced denominators of b/1000 is 3000. The only
positive multiple in the preperiod is 3000. If j spikes precede the
start and n fall in the window, the start must be strictly after peak j
and at or before peak j+1. Its end must similarly lie between peaks j+n
and j+n+1, with the same open and closed endpoints. Union over j, then
intersect over recordings. The only remaining start is sample 2000
on the zero-based clock.

Bias relative to Pre in Hz, mean ± between-fly SEM, 12 flies per panel.

| Panel | Mid | 5 min | 1 hour | Paired change from 5 min to 1 hour |
|---|---:|---:|---:|---:|
| PPL101 | +1.24 ± 1.74 | +2.96 ± 1.68 | +0.78 ± 1.67 | −2.18 ± 2.37 |
| MBON11 | −22.16 ± 3.98 | −32.85 ± 5.07 | −12.12 ± 5.26 | +20.73 ± 4.32 |

At five minutes the MBON changes in R+ and R− are −47.28 and
−14.43 Hz. The contrast is negative in **12 of 12**, and all
leave-one-out means fall between −35.15 and −29.50 Hz. At one hour
it is negative in nine and positive in three, with less negative bias
than at five minutes in 11. With the originally proposed five-second
baseline the corresponding means were −34.15 and −12.60 Hz and
all 12 moved toward higher bias. The estimator affects individual
conclusions. The pre-stimulus background bias alone is +4.25 Hz
at five minutes with the three-second window. It cannot by itself
account for −32.85 Hz.

This is a quantitative **output** target for the matched conditioning
assay. PPL101 and MBON11 are independent panels, not paired measurements
of a causal transfer. The electrode stimulus, odours, head fixation and
earlier tests differ from the physical pitch experiment. Do not use the
numbers as per-contact updates, a dopamine scale or a required margin in
degrees. A direct test needs a matched stimulus protocol and upstream
sensory recruitment as well as the output cells.

```sh
python -m simplified_flight.gamma_cohort /path/to/huang
python -m simplified_flight.gamma_background_inverse /path/to/huang
```

The input folder contains Figure3.zip and workbooks 8, 15 and 16
from the original publication. The archived derived files are
gamma/paired.json and gamma/inverse.json.

## Transfer check in another assay

Freeze the above [2,5) and [5,10) second windows and the first-five-second
alternative. The metadata in [Figure2.zip](https://zenodo.org/records/10998457)
and the [Extended Data 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM13_ESM.xlsx)
and [4](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM14_ESM.xlsx)
workbooks show two matching panels of five single-odour responses per
cell type. For untrained PPL101 use the first block of sheet Panel d–h
in workbook 13. For MBON11 use the first block of Panel g in workbook 14.
The answer values in these panels have not been used to select either
window. The orange/blue conditioning results remain separate.

Use filename tags BEN_H, OCT, BEN_L, EtA and VIN in table order
(3% benzaldehyde, 1% octanol, 0.3% benzaldehyde, 1% ethyl acetate,
apple cider vinegar). Match flies by ID only. For each panel and
window report absolute differences, counts failing to reproduce the
table at its 1/15 Hz resolution, and first mismatches. Do not adjust
pairing or windows in response to disagreements. Only if all rates
match on that resolution does the response rule transfer to that panel.
File identities do not prove independent animals across publications
or panels. The test concerns transfer of the observable to an untrained
odour protocol, not validation of a simulator or learning mechanism.

A second question is whether large unreinforced teacher bursts could
be **ordinary even in these voltage records**, if the earlier comparison
was limited to background. Use all twelve 10 s shock records (Panel ad,
PPL1-v1) and all 60 untrained odour records per cell type (Panel c).
For each fly take the maximum over all contiguous intervals of the
same length as the 350 ms sham trajectory, and repeat with one extra
recorded frame. Using the entire recording makes this an upper bound for
any fixed window after any event. Reuse the recorded bilateral counts
in [the earlier comparison](TEACHER_BACKGROUND.md). Do not infer local
dopamine concentrations, align an unrecorded stimulation clock, equate
heat to shock or convert the sample maximum to a physiological ceiling.

### The response rule does not transfer unchanged

[Reader](../../simplified_flight/gamma_observer_transfer.py) ·
[Errors and all maxima](../../reports/gamma_observer_transfer.json) ·
[Archive](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/eba7c67d9b566f29fbd7ca395bce3fd352053105/flight/finite-input-20261229)

| Panel | Disagreements, 3 s / 5 s baseline | Mean absolute error, 3 s / 5 s (Hz) | Largest number of detected peaks in 350 ms |
|---|---:|---:|---:|
| PPL101, odour | 59/60, 59/60 | 0.503 / 1.442 | 27 |
| MBON11, odour | 58/60, 60/60 | 0.751 / 1.389 | 41 |
| PPL101, shock | outside this response comparison | — | 32 |

These numbers compare rates after rounding both to the Fig. 3 grid
of 1/15 Hz for the disagreement counts only. The other workbooks do
not in general use this grid. For example, the MBON first 3% BEN
response is 21.78582 Hz and cannot be expressed as a difference of
whole counts over three and five seconds. Keep the two protocols
distinct. No search for a different window or smoothing rule was made.

The 351 ms sensitivity gives exactly the same maxima. The two earlier
unreinforced pitch simulations had 68 spikes in each model PPL101 and
69–77 in each MBON11 over 350 ms. Those counts exceed even the maxima
over untrained odour and three-shock trials. The raw observations are
detected peaks. The preparations, sensory input and detection losses
could differ. No maximum is asserted for a living fly.

```sh
python -m simplified_flight.gamma_observer_transfer /path/to/huang
```
