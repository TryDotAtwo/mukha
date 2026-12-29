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
