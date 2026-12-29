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
