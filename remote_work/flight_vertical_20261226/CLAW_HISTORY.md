# Can an angle-only signal recover the history of the tibia?

The [live diagnostic](../../simplified_flight/resident_pilot.py) can
inject a rectified increment at one right claw candidate. Its transfer
from knee angle to this increment is memoryless. Neural dynamics,
refractoriness and feedback in the full model do have memory. They
are not identified by the form of the increment.

[Mamiya et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481666/)
imaged the right T1 claw population in passive 18° steps at 240°/s
with 3 s holds in each direction. Figure 5D reports normalized
activity at the end of a hold for each preferred and opposite direction.
The authors used **actual tracked** angles with interpolation to a 5°
grid for averaging. Nominal stops alone cannot establish exact equality
of the two angle histories. The response is aggregated in each of the
two branches over ten flies. Repeated sweeps are not new animals.

## Choice of comparison

A nonzero loop can arise from the indicator itself. Before implementing
a history law for the receptor, bound the contribution of all earlier
activity after an identical hold. Take the nonnegative observer in
[Dallmann et al.](https://doi.org/10.1038/s41586-025-09554-2) with the
[authors' time constants](https://github.com/chrisjdallmann/feco-inhibition/blob/e1233f4a987c532c9f1ab42273af21a0a6a50393/code/utils/imaging_predict_gcamp.m).
They used the Mamiya recordings for calibration. This is a check of
the scope of a proposed observation equation on its calibration data,
not independent validation. The combined claw polynomial and its
10° change of coordinates across tracking rigs cannot be equated to
an individual branch or to activation in a single MaleCNS neuron.

Let the instantaneous signal entering a unit-area observer have
range R in units of the reported normalization. With a = 0.03 s and
b = 0.30 s its continuous double-exponential kernel integrates to

    T(d) = (b exp(−d/b) − a exp(−d/a)) / (b−a)

on the tail of ages d or more. If the last d seconds at the same
angle agree in drive, then |Δ| ≤ R T(d). This holds for arbitrary
earlier bounded signals, either direction of travel, and arbitrary
instantaneous angle tuning. For a time average use the first time
included in that average as d. With different recent drives bounded
by ε, the bound becomes R T(d) + ε (1−T(d)). The same argument
applies to a finite sampled kernel using its actual normalized
tail sum. Equality of recent drive is an explicit assumption.
Unmatched angles, interpolation, output nonlinearities, calcium
kinetics, peripheral memory and other neural dynamics are distinct
alternative explanations.

The qualitative hysteresis and a possible sign discrepancy between
D and E are already visible. Check the two directions separately
on the published grid. Preserve the ordinate convention as printed.
Compare E to both signs of the within-branch difference, using only
unambiguous trace regions. Retain unknown areas, including overlaps,
instead of fitting traces through them. Report conditional constraints
on the necessary prior range or observation timing. The calibration
does not supply a spike count, a missing contact or a motor command.

## Tracked-angle discrimination before computing the contrasts

Use both X-branch clusters of every ramp-and-hold record in the
[authors' archive](https://faculty.washington.edu/tuthill/docs/Mamiya2018Data.zip).
The [existing polarity table](../../reports/mamiya_claw_angle_polarity.json)
identifies X cluster 2 with flexion and 1 with extension in *all* trials.
Use both labels in both orders. This avoids identifying receptor tuning
from a successful control response. These labels are within-trial pixel
groups. Matching a label is not tracking the same axon. Use file fly
numbers within each order, report separately and do not add the two
sample sizes.

The inset shading covers five calcium frame centres, 6.50 to 2.50
frame intervals before the midpoint of the next steepest tracked step.
Locate steps on angle only, in the signed protocol order. Use the
last five indicated frames with a separate shift of one frame each way.
The two sweeps give eight nonterminal pairs, omitting the turn and
the final incomplete hold. Use every such pair. Normalize fluorescence
by its own row peak. First compare the interior stops and then check
linear interpolation of the two measured curves to the paper's 5°
grid without extrapolation. Give each fly equal weight. Use the
flexion side below 90° and extension side above 90° for the preferred
half comparison, from the minimum reported for this preparation.
Restrict grid averages to complete coverage. Show all other points
separately. Contrast is the direction activating the cluster minus
the opposite direction in both orders. A first-versus-second sweep
effect can mimic a preferred direction in only one order.

For unequal angles let W be the one-dimensional transport cost
between the two kernel-weighted histories in degrees. Combine only
the common measured ages, averaging over the same frames and stops
on both sides. If the instantaneous signal has Lipschitz constant L,
then |Δ| ≤ L W + R T, with T the unmatched kernel mass.
Indeed a signed mass with total zero contributes the sum of its
prefix masses times adjacent differences of the signal, each at
most L times the intervening angle gap. Thus W is the sum of
absolute prefix masses times those gaps. For any monotone signal
on the preferred half one can also bound the signed effect with
no slope limit. Discard a matched age to the range term if either
angle lies outside that half. On the rest a monotone signal is a
nonnegative mixture of upward steps in the preferred coordinate,
of total height at most R. The largest positive difference in mass
above a possible step gives the remaining multiplier of R.
This tests conditional explanations at the recorded cadence. It
does not model unobserved within-frame motion. Report required
scales or residual bounds, with no fitted biological cutoff.

## A history test without fitting a range, gain or time constant

A fixed double exponential can be too specific. To test the larger
family, compare two portions of one row at the same lag to their next
step. Let x be the angle relative to the minimum, oriented so increasing
x is preferred. Assume a common nondecreasing instantaneous drive for
x ≥ 0. Find intervals on which x in the activating passage is always
no greater than in the opposite passage, with both on that side.
Across such intervals the difference in drives F must be nonpositive.

Use the difference D of the two observed outputs and allow two stages

    Z[k] = b Z[k−1] + c F[k]
    D[k+1] = a D[k] + e Z[k].

Initial states are arbitrary. Coefficients are shared by the two
passages, with 0 ≤ a ≤ 1 and b,c,e ≥ 0. In particular this includes
all positive rise and fall times of the sampled double exponential,
in either order and with any gain. A common constant baseline cancels.
A coincident final update works too if ordering holds through its
input. These assumptions do not cover additional delay, several
independently filtered inputs, varying gains between passages, or
a separate adapting or nonmonotone neural stage.

Suppose there are three disjoint consecutive-in-order blocks with
mean differences S, T, U, where T < min(0,S) and U > 0. There must
be ordered individual samples s,t,u with D[s] ≥ S, D[t] ≤ T,
D[u] ≥ U. If Z were always nonnegative from s through t−1, then
D[t] ≥ min(0,D[s]). Therefore some Z there is negative. The ordered
drives keep Z nonpositive afterwards. Starting with D[t] negative,
D[u] cannot be positive, a contradiction. One leaky stage by itself
also forbids U > max(0,T).

Use the five inset frames for U and every disjoint pair of earlier
five-frame blocks for S and T, never crossing a reversal of the
measured driving order. Keep the full trade-off between two error
bounds. With independent per-frame angular error at most h, both
conditions hold if h is at most the minimum preferred coordinate
and half the gap at every sample. With absolute per-frame response
error r measured in fractions of that row's recorded peak, the
three inequalities survive whenever

    r < min(−T/2, (S−T)/4, U/2).

This is a deterministic necessary condition. Maximizing the violation
provides a lower bound on worst-case error of a whole trace, with
no p-value, noise model or assumption of independent frames. The
number of blocks is not replication. Distinguish the failure of this
class from localization of any memory in a sensory neuron.
## Results on the source recordings

[Printed ordinates](../../simplified_flight/claw_figure.py) ·
[Tracked histories](../../simplified_flight/claw_history.py) ·
[Order witnesses](../../simplified_flight/claw_order.py) ·
[Processed data, per-fly windows and error frontiers](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/7ddf0047f22d92811eda27ad927899372f969f7b/flight/claw-history-20261229)

The [vector PDF](https://faculty.washington.edu/tuthill/docs/mamiya_2018.pdf#page=9)
gives 29 shared printed vertices in flexion and 28 in extension.
Where the line thicknesses resolve both signs, all 25 and 24
respectively put E opposite to active minus opposite in D.
Only 24 and 23 vertices agree with the *magnitude* after sign
reversal within the vertical stroke allowance. These are geometric
intervals, separate from SEM. D and E could use different sets of
flies at some angles, and the caption does not give algebraic operand
order. No sign or ordinate from E is applied to the recordings.

The inset covers 5.168 frame widths. Recovered motor transitions are
24 or 25 frames apart. The sampled start and terminal positions do
not both supply a full hold after a measured transition. The eight
complete interior stops give common interpolation coverage 45–150°.
The preferred-side grid includes 45–85° for flexion, 95–150° for
extension, with the same ten flies throughout. The stop mean instead
uses all pairs that are on the preferred side by their two measured
angles. Each row below has ten local fly labels.

| First motion | Preferred | Mean Δ by stops | Mean Δ on grid | Positive on grid | One stage excluded | Two stages excluded |
|---|---|---:|---:|---:|---:|---:|
| Flex | Flex | 0.11334 | 0.11306 | 10 | 10 | 9 |
| Flex | Extend | 0.21520 | 0.16137 | 9 | 10 | 9 |
| Extend | Flex | 0.15758 | 0.12599 | 10 | 9 | 8 |
| Extend | Extend | 0.10458 | 0.10559 | 10 | 10 | 10 |

All forty stop means are positive. The same sign counts and the
same within-row exclusions persist at the two shifted readouts.
Forty means describe two clusters and two orders. They are not
forty independent animals. Mean differences are fractions of the
measured peak. The grid uses full common coverage and excludes
terminal holds, so the numbers need not reproduce the printed lines.

At exact recorded angles the maximum two-stage lower error bound
per row ranges from 0.0026 to 0.0815 of peak among the 36 rows
with an exclusion. For example the third fly in the extension-first series,
extension cluster, gives a joint witness up to about 0.7594° angular
uncertainty per sample and below about 0.05517 of peak optical error.
Each point on the reported frontier corresponds to one choice of
the three blocks, so marginal maxima must not be combined.
The joint instrumental error and the latent state between samples
are unknown. Each row may average repeated trials, so a nonlinear
operation on a mean trajectory can also differ from the mean of the
trial responses. A failure on these exported series is not an
animal-level rejection of a specific molecular mechanism.

In particular the result limits the use of a simple rectified opening
plus a calcium kernel to explain the population signals. It does not
exclude the separate central dynamics already present after an input
to 913052, establish which input it receives, or locate a new state
in the receptor, tendon or synapse. No current enters the flight
session from these tables. For a measurement model that includes
a separate state, use a different motion protocol to test transfer
before any sensory or motor deployment.

```sh
python -m simplified_flight.claw_figure mamiya_2018.pdf claw_figure.json
python -m simplified_flight.claw_history Mamiya2018Data.zip claw_history.json
python -m simplified_flight.claw_order Mamiya2018Data.zip claw_history.json claw_order.json
```
