# A contact-level test for a published slow learning rule

The [active mark](LOCAL_EXPRESSION.md) cannot directly change normalized
release at the ten-second probe. Extending that decay until it passes
would set a kinetic constant from the desired result. Before changing the
model, test a mechanistically different, published alternative.

[Aso et al., equations 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC6948953/)
separate the DA and NO drives at KC to MBON contacts from slower
expression. The authors fit choice data. Use their reported multiplicative
version and original units. Do not fit new parameters. Carry both readings
of the duplicated DA background subscript. Also give the bound with no
loss of the DA trace and no NO opponent. Show DA alone, NO alone, both,
no induction, opposite order and a non-overlapping pairing with equal
command lengths. Observe both ten seconds and the first post-training
test range. The no-overlap controls are defined at the level of the
paper's binary activities. No assumption about an actual 1 ms flash
eliciting just 1 ms of dopamine is justified.

[Hige et al., Fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674068/#F3)
reported a 90% mean loss of charge after a one-second odor pairing.
The sign was already cited in Aso et al. The numerical target was seen
before this analysis. This is a test of literal transfer across assays.
Use a generous one-second overlap, the full 1.4 s charge window and
the interval spanning odor onset through the end of the last of the
four light pulses as separate conditional envelopes. Keep the
unrestricted minimum required overlap explicit. Do not infer the actual
dopamine or KC activation duration from these windows.

Bound the fractional loss under identical pre/post presynaptic trains,
fixed nonnegative contributions to the measured evoked charge, fixed
baseline, no other changing input and linear transfer of the proposed
weights. Report both universal coverage and contact coverage of the
actual two MaleCNS targets. Give the maximum over all single pairs and
the fractions with equal per-contact activation within each KC type.
These fractions are not measured odor ensembles. A failure rules out
only the specified transfer, even if the same kinetics preserve a
detectable effect at ten seconds. A success would motivate a separate
decision about the physical KC and DAN inputs. No direct commands,
odor labels or empirical choice readout enter the flight policy.

## The expression filter survives, the direct one-second effect is too small

[Equations and graph calculation](../../simplified_flight/aso_transfer.py) ·
[Per-type and per-time results](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/a5aa06fa30f90ed9f0586c455bbadc60aa055295/flight/gamma-time-transfer-20261229)

Use D and N for the expressed DA and NO contributions. During coactivity,
d rises toward 1 at A_D = 4.3 per minute, and n at A_N = 0.96 per minute.
Teacher-only input relaxes them with B_D = 0.26 and B_N = 0.16 per minute.
D and N track d and n with time constants of 30 s and 600 s. The
multiplicative weight relative to naive is (1−D)(1+N). The fitted
background rates are 0.0027 and 0.0016 per minute. The source repeats
the DA subscript. The calculation includes both orders and silence.
These constants were inferred or assumed in a behavioral model.

Each state starts at zero. Dropping all losses gives an upper envelope
d ≤ 1 − exp(−A_D L) for total coactivity L. The positive tracking filter
cannot exceed the previous maximum of d. Since N ≥ 0, the weight must
remain at least exp(−A_D L). Summing with any nonnegative baseline
contributions preserves the bound. A fixed residual contributes no
depression and only reduces the possible effect. No probe latency,
NO strength, or release timing inside an overlap can remove this bound
while the equations and total overlap are fixed.

| Conditional upper limit on L | Largest possible loss |
|---|---:|
| 1 s, odor duration | 6.916% |
| 1.4 s, charge integration window | 9.546% |
| 1.701 s, onset to end of fourth light pulse | 11.477% |

The [reported charge reduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674068/#F3)
was 90 ± 3.7% (mean ± SEM, five cells). It is averaged over post-pairing
probes. The ceiling holds at each probe and hence also for their average.
Reaching the mean by this multiplicative term alone requires **at least
32.13 s of effective coactivity**. This is a necessary duration, not an
estimate of KC or dopamine persistence. Even if the model attained its
1.701 s ceiling, an additional multiplicative factor would need to remove
about 88.7% of the remaining response to reach the observed mean.
This comparison does not exclude network effects, a changed evoked
population, cancellations in a baseline-subtracted charge, or a nonlinear
observation operator. It does not refute the behavioral model in its own task.

| MBON11 | Selected / all KC contacts | KCγ-d | KCαβ-p |
|---|---:|---:|---:|
| 10704 | 10281 / 16863 | 883 / 1187 | 6 / 193 |
| 11402 | 13055 / 24597 | 1030 / 2086 | 92 / 365 |

Each MBON has at least one entirely selected pair. The universal
single-input ceiling therefore cannot be tightened just by mentioning
the mask. Under equal per-contact activation, multiply the ceiling by
the fraction in the table. The actual activated ensemble is unknown.

### Equal-duration diagnostic

The rectangular DAN *activity hypothesis* runs continuously from
the first pulse onset at 0.2 s through the fourth pulse offset at
1.701 s. It overlaps 0.8 s of the 1 s KC window. A reverse window places
the last pulse onset 0.5 s before the odor. A delayed window starts
one nominal interstimulus interval after odor onset. Only the forward
and simultaneous schedules have positive overlap. At each readout,
reverse, delayed, KC-only, DAN-only and induction-off retain weight 1
with this binary interpretation. The main forward case gives the following
weights after the end of both commands.

| Background convention | 10 s | 120 s | 150 s |
|---|---:|---:|---:|
| As listed | 0.98304 | 0.94785 | 0.94777 |
| Swapped | 0.98304 | 0.94775 | 0.94765 |
| Silent | 0.98304 | 0.94762 | 0.94748 |

The bundle also reports individual branches, a common clock after all
schedules and a fixed delay from each teacher offset. These controls
test the equations in isolation. Neither rectangular input was delivered
to the brain. The older rule loses its direct effect, while this alternative
retains a small one but fails the rapid, linear charge-transfer target.
Neither has been adopted as a physiological flight rule.

```sh
python -m simplified_flight.aso_transfer resources optic/selected_pairs.npz aso_transfer.json
```

Use [the same selection and staged graph](VISUAL_CONTACT_ACCESS.md#recorded-access).
