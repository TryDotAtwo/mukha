# Two independent readouts for the gamma1 hypothesis

## Synaptic expression

Use [Yamada et al. 2024, Methods and Fig. 2C–D](https://doi.org/10.1113/JP285745)
as a published challenge to a mechanism. The group effect is already
known. There is no hold-out claim. The two observables are first EPSC
and paired-pulse ratio (PPR). Stimulus timing relative to individual
spikes, the number recruited and voltage-clamp transfer remain assumptions.

Suppose each test pulse evokes exactly one event from the same set of
presynaptic units, with no other intervening release. Suppose the
measured currents resolve both pulses and are positive linear sums of
release with fixed weights, and the baseline has zero mark. In particular
we assume that subtraction of the single-pulse trace does not contaminate
the second amplitude. All amplitudes below are magnitudes.

First pulses are separated from the preceding pair by at least 9.6 s.
The second pulse follows by 0.4 s. At the first and second pulse each
resource has recovered to at least a and b respectively, where
a = 1 − exp(−9.6/tr) and b = 1 − exp(−0.4/tr). With one stationary
multiplier per contact during each reference and four-pair set,
b ≤ PPR ≤ 1/a. This holds for heterogeneous multipliers and any
nonzero drive. The normalized post/pre ratio is at most 1/(ab).
For the pinned mark after at least 150 s without induction, replace
the numerator 1 by 1/(1−m_max) using exp(−m) ≥ 1−m. Report conservative
bounds by rounding the number of time constants down and using e > 8/3.

### Allow a different decay time at every synapse

For all binary histories from the resting state under the same induction law,
x ≤ 1+tx/h and c, drive ≤ gain/h. Hence the mark production rate is
at most K = (1+tx/h) eta gain/h, giving m ≤ K τ when its lifetime is τ.
On a passive interval starting at t ≥ 150 s − h after induction, the
normalized multiplier p = exp(−m) has derivative m exp(−m)/τ. This is
bounded both by 1/(e τ) and K exp(−t/τ). Split at t/τ = z, the first
positive integer such that z (8/3)^z ≥ (8/3) K t, evaluated at the
earliest allowed t. Over 400 ms the increase is at most D = 0.4 z / ((8/3) t).
The bound includes the transient between individual time steps by
continuous exponential interpolation of passive decay.

In units of total fully recovered basal drive let U be the weighted
average of the normalized multipliers at the first pulse. Then EPSC1
is at least a U and EPSC2 at most U+D. Let A be the first amplitude
divided by its baseline and R the PPR divided by its baseline. Since
baseline EPSC1 ≥ a and baseline PPR ≥ b,

    A (R−1) ≤ [D/b + (1/b − a)] / a.

This second claim requires the same first-pulse observations and
weights in both readouts, or a matched set using a ratio of averages.
For matched individual values, Cauchy–Schwarz bounds the unknown sample
covariance, giving mean[A(R−1)] ≥ mean(A) mean(R−1) − (n−1) SEM(A) SEM(R).
Allow rounding at the displayed decimal. This is an algebraic constraint
on the reported sample, not a confidence interval for the population.
An average of ratios over minutes, drift relative to a separate reference
pulse or stimulus-dependent spike multiplicity can break the comparison.
Require the raw per-sweep records before making that stronger claim.

## Delayed specificity at the MBON

[Martinez-Cervantes, Shah et al., Fig. 3](https://cdn.elifesciences.org/articles/79107/elife-79107-v2.pdf#page=7)
used forward versus backward conditioning without preconditioning and
tested four odors five minutes later. Direction and the authors' tests
are public. Inspect source metadata before reading numeric responses.
Use the control genotype as primary and keep the Rac1 manipulation
separate. For each odor report backward minus forward mean of the
authors' 5 s responses, and the probability of a larger backward
response across displayed observations with half credit for ties.
For specificity compare the MCH difference with each of OCT, PA and
EL separately. Keep identities if supplied. Without identifiers do
not infer a paired covariance or assign independent units to frames.
No fitting of gamma1 dynamics, transfer to heat or flight, or conversion
of calcium into synaptic release.

## Limits and source layout

[Run 52446200887](https://github.com/TryDotAtwo/mukha/actions/runs/52446200887) ·
[calculation](../../simplified_flight/paired_response.py) ·
[bounds](../../reports/paired_response.json) · [worksheet layout](../../reports/odor_layout.json)

With a 40 ms resource time, even arbitrary stationary multipliers
give a PPR change below +0.0055%, versus the reported +91.4% mean.
Allowing arbitrary passive exponential lifetimes with the other profile
parameters fixed gives the conditional upper bound 0.016056 on A(R−1).
The lower bound from the rounded summary under matching is 0.34218.
The paper reports a separate reference trace and averages. Treat the
second comparison as conditional until individual response and reference
sweeps and their aggregation are known. A stationary scaling on its own
already fails under the specified linear readout. This outcome favors
measuring the two-pulse response, recruitment and observation model
before attempting any fit to memory duration.

The source workbook contains marginal observations and no fly IDs.
Use the worksheet values unchanged. For the additional question of
specificity uncertainty, report the range of standard errors of the
difference in odor contrasts if columns within each training condition
represent the same flies in arbitrary order and the arms are independent.
The rearrangement inequality gives the bounds by pairing same and reversed
ranks, respectively. These are conditional sampling summaries.

## Reported calcium responses after five minutes

[Source workbook](https://cdn.elifesciences.org/articles/79107/elife-79107-fig3-data1-v2.xlsx) ·
[Run 52446367811](https://github.com/TryDotAtwo/mukha/actions/runs/52446367811) ·
[observations](../../reports/odor_response.json)

Control has 10 values per arm and Rac1N17 has 11 backward and 10
forward values. The table uses the workbook scale. Multiply by 100
for the figure's percent scale according to the sheet note.
The last column is the fraction of all cross-arm pairs in the control
where backward exceeds forward, with half credit for ties.

| Odor | Control backward | Control forward | Difference | Rac1N17 difference | Control fraction |
|---|---:|---:|---:|---:|---:|
| MCH | 1.052 | 0.474 | 0.578 | 0.678 | 0.82 |
| OCT | 1.246 | 1.424 | −0.178 | 0.156 | 0.40 |
| PA | 1.311 | 1.375 | −0.064 | 0.299 | 0.43 |
| EL | 1.289 | 1.495 | −0.206 | 0.383 | 0.34 |

The MCH difference exceeds each comparison by 0.641 to 0.784
in controls. A uniform additive order effect cannot produce those
sample means exactly. Individual covariance cannot be reconstructed.
For instance, conditional on the same flies across odors, the MCH/OCT
difference of 0.755 has possible standard errors from 0.090 to 0.413.
Do not interpret the table as an individual contrast, a release
probability, an endogenous teaching signal or evidence of flight memory.
