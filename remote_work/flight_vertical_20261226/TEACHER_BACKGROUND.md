# Which direct inputs drive the archived dopamine cells?

Before reading the Huang values and decomposing the two short full-network
histories, lock the following comparison. If the counts are already outside
the measured background range under the assumptions below, extending that
same putative baseline cannot repair it. Identify an input to investigate
before any longer memory experiment. No gain, spike threshold or stimulus
timing will be chosen from the outcome.

## Reference and operating points

[Huang et al.](https://doi.org/10.1038/s41586-024-07819-w), Extended Data
[5f](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM15_ESM.xlsx)
and [6g](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM16_ESM.xlsx)
supply five-second baselines in PPL1-γ1pedc and MBON-γ1pedc. Use the
pretraining columns before both CS identities, 12 females per cell type.
Report both columns and the within-fly mean. Take the larger observed
maximum across columns as the most permissive empirical comparison.
Five seconds times a mean rate is a count equivalent, potentially
averaged across trials. It is not a population upper bound.

For every cell, a prefix containing N spikes constrains the mean of any
containing five-second record from below by N/5 Hz, even with complete
silence thereafter. Use [350 ms point APL histories](LOCAL_EXPRESSION.md)
and [135 ms point APL](GAMMA_SESSION.md) and [spatial APL](RETINAL_SLOPE.md)
histories. Never count overlapping branches as independent animals.
Only compare the lower limit to the empirical envelope as a conditional
test of **using that prefix as baseline**. These dark-start, illuminated
cockpit transients in a male reconstruction differ from adapted olfactory
baselines in females. An exceedance can rule out that identification under
the envelope. A non-exceedance cannot establish a match.

## Fixed-input intervention

Use the common sham, +12° and lower excitation starting conditions.
Take the point induction prefix and switch to its passive continuation at
the archived split. Join the spatial prefix at the same split to the
retinal-current continuation. These commands differ in the APL operator
and the handling of retinal return current, so do not attribute every
difference between them to APL. Freeze all presynaptic emissions, sum
every signed contribution in source-row order, and retain the full delay,
refractory loss and reset. Verify the point PPL101 voltage and spike
traces and bound the recorded spatial traces before the intervention.
The APLs make direct contacts onto both cells. Bound their spatial output
at every contact between zero and the maximal clipped local release.
Do not fill a missing graded response with an invented spike train.

For each teacher, remove only direct KCαβ, KCγ, or all direct KC arrivals,
one group at a time. Also evaluate the complementary KC-only excitatory
drive with the same APL boundary. The first two groups were implicated
under different olfactory states. Compare count intervals. A disjoint
reduction for both cells singles out a group for further checks. This
is an intervention in the readout at fixed traffic. It does not predict
network compensation, local DA, or the change in a learned action.

## Result

[Baseline](../../reports/teacher_baseline.json) · [two-row replay](../../reports/teacher_inputs.json)
· [source](../../simplified_flight/teacher_inputs.py). Mean over flies after
averaging the two pretraining periods was 18.64 Hz for PPL1-γ1pedc and
36.86 Hz for MBON-γ1pedc. The highest single-column values were 27 and
65.8 Hz (135 and 329 spikes per 5 s on the reported scale). Even 68 PPL
spikes accumulated during 350 ms only force a five-second mean of at least
13.6 Hz. This lower bound is inconclusive and cannot justify stationarity.

| APL | PPL101 | Observed | Unaltered | Remove αβ | Remove γ | Remove all KC | Only positive KC and APL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Point | 11327 | 8 | 8 | 7 | 2 | 0 | 8 |
| Point | 11900 | 8 | 8 | 7 | 2 | 0 | 8 |
| Spatial | 11327 | 11 | 10–11 | 10 | 7 | 0 | 10–11 |
| Spatial | 11900 | 11 | 10–11 | 10 | 7 | 0 | 10–11 |

Columns after Observed are outer count bounds for fixed presynaptic
histories. All 2,700 point voltage samples and events were reproduced.
For the two spatial recordings, each teacher has direct APL input (49 and
58 contacts). The 2,700 voltage samples and events are compatible with
the corresponding interval updates, conditional on the preceding
recorded voltage and spike. This is a necessary consistency check only.

For count bounds the recursion begins at rest. At each candidate last
reset, advance the nonfiring voltage and trace intervals with nonnegative
coefficients. The active input is the actual point sum with each signed
spatial APL contribution bounded before adding point events. Allow a
reset whenever the upper voltage exceeds threshold. Continue the
nonfiring branch only while its lower voltage does not exceed threshold.
At a reset the trace vanishes, and arrivals during the refractory period
are lost. For the next eligible tick only the extreme prior spike counts
are needed, since input histories are fixed or relaxed independently.
This can include unattainable histories, but cannot exclude an admissible one.

Both direct γ interventions reduce the count even against the most
permissive spatial bounds. The smaller αβ effect need not be separated
from the spatial interval. This motivates checking recurrent γ recruitment
with the upstream boundary held fixed, before trying any new gain. No
upstream circuit was modified in this calculation.

Reproduction from the repository root requires the pinned Huang workbooks,
`graph.zip` from [the original release](https://github.com/TryDotAtwo/mukha/releases/download/data-2026-09-27/mukha-data-derived.zip),
and the three flight ZIPs stored under `stash/flight/` as listed in the
[archive inputs](../../tools/publish/local_session_20261229.json).
The first command also works without the directory by reading the public
spreadsheets directly.

```sh
python -m simplified_flight.teacher_baseline /path/to/workbooks > baseline.json
python -m simplified_flight.teacher_inputs stash graph.zip baseline.json
```

## Matched durations from the released spike times

The count-equivalent comparison above did not reject a five-second
baseline. We then located the individual peak indices in
[Figure3.zip](https://zenodo.org/records/10998457), folders
`Panel e/Imaging1-Pre/PPL1-v1` and `Panel f/Imaging1-Pre/MBON-v1`.
The 48 first-five-second counts reproduce every corresponding cell of
the Excel sheets, including the MBON peak at MATLAB index 5000. This
resolves the boundary convention before looking at the short-window
counts.

For **each** fly take the largest number of spikes in any contiguous
135 or 350 ms window entirely in either five-second baseline. Keep
each odor separate before the within-fly maximum. Use half-open
intervals and the recorded 1 ms sampling. Also allow one additional
frame at the right edge as a conservative sensitivity to quantization.
The comparison uses the largest of the 12 fly maxima per cell class.
Report the number of flies reaching the model count. A window is not
an independent animal. An exceedance rules out this modeled segment
as an exact replay of those observed peaks in an interval of equal
duration, subject to spike detection. It does not rule out unrecorded
flies, other stimuli, or different preparation and adaptation.

An early quiet part of the illuminated-cockpit recording can hide a
short train. For each 135 ms train containing at least two spikes,
also compare the span from its first to last peak with the shortest
span of the **same number** of consecutive recorded peaks in a single
baseline. Report ties and the one-frame allowance. These are
descriptive concentration tests, not fitted thresholds, cell-specific
calibration or estimates of population probabilities.

### Equal-duration outcome

[Results by fly](../../reports/teacher_spike_windows.json) ·
[Executable comparison](../../simplified_flight/teacher_spike_windows.py)

| Model segment | PPL101 counts | largest recorded PPL1 count | MBON11 counts | largest recorded MBON count |
|---|---|---:|---|---:|
| point 135 ms | 8, 8 | 10 | 6, 9 | 12 |
| spatial 135 ms | 11, 11 | 10 | 8, 12 | 12 |
| point +12° 350 ms | 68, 68 | 15 | 69, 76 | 27 |
| point −12° 350 ms | 68, 68 | 15 | 69, 77 | 27 |

Even where 135 ms counts overlap, all eight modeled bursts are more
concentrated than observed. For example, the eight point PPL spikes
span 27.7 ms against a minimum of 50 ms. Eleven spatial PPL spikes span
31.2–31.3 ms against 143 ms. One extra frame changes none of the
empirical count maxima or these concentration conclusions. These are
author-detected peaks. Timing uncertainty does not cover missed peaks.

The illuminated start cannot stand in for the measured preodor background
in these cells. The observation is conditional on these two cohorts of
female animals and a distinct modeled preparation. It does not identify
a gain, the response to this cockpit, an error in any particular
photoreceptor, or a dopamine concentration. Next locate the pre-KC
source in the [recurrent replay](KC_LATERAL.md). A blackout, an
adapted scene and a physical increment would have distinct meanings.

Use the two original XLSX files and Figure3.zip together in one directory.

```sh
python -m simplified_flight.teacher_spike_windows /path/to/huang stash
```
