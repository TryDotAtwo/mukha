# What is identifiable before a flight?

The pitch command explicitly selects an archived torque replay, a lower
or upper candidate excitation, or a point-valued identified transfer.
The last choice fails at setup when observations leave a range or
any requested muscle has no assigned motor unit. The
endpoints bind the unit IDs, per-muscle survival, individual gains and
sources into the snapshot. They bound excitation for fixed spike trains.
They cannot bound a subsequent contact angle or the closed sensory loop.
The physical path uses mirrored muscles and held activation. The nerve
map is a candidate restriction. Unassigned events are reported.

A silent archive can have complete event coverage with incomplete
muscle coverage. `motor_projection` lists source IDs, empty muscles,
unassigned bodies and additional label-only matches excluded by this
projection. For an empty assignment every survival in [0,1] is
unobserved. Both conditional simulations retain the historical
disconnected zero drive from rest. A restored nonzero level on such
a channel is inconsistent. The zero drive establishes no upper bound
for a missing axon or a muscle absent from the model. Even when all
modeled muscles have sources, completeness of the biological map is
a separate question.

## Timing criterion

Before any calibration, select right foreleg candidates present in both
recorded directions of the pitch task. Keep all other events in the
inventory. For an isolated unit let g be its event gain, q = 1−g and
d its per-tick survival. The pre-actuator excitation u decays by d
before an event adds g(1−u). The derivatives of this update with
respect to the old level, d and g are nonnegative on the unit box.
The closure of possible gains and survival is [0,1] in this hypothesis.

Consider the time sum A of excitation over all future ticks, with zero
spikes after the saved history. This extra assumption removes differential
right-censoring. It is a mathematical diagnostic independent of any
flight outcome. For events at t_i, each previous event contributes
g d^(t_j−t_i) q^(j−i−1) just before event j. Summing the recurrence from
rest and including the tail gives

    (1−d) A = n g − g² Σ_(i<j) d^(t_j−t_i) q^(j−i−1).

At equal counts, the sign of A_plus − A_minus for 0 < g ≤ 1, 0 < d < 1
is the sign of the minus gap sum minus the plus gap sum. Test whether
the polynomial has a unique interior sign change for every q. A simple
root at 1, opposite signs near 0 and 1 and two coefficient sign changes
suffice by Descartes' rule. To bracket every crossing, certify monotonicity
in q via prefix sums of the gap coefficients at each positive q power.
If these conditions fail, leave the result undecided. The program uses
exact integer signs at binary64 points up to adjacent representable
endpoints. Zero gain gives equality. Survival 1 has no finite full tail.

An isolated event with measured baseline, peak and decay can distinguish
these regimes under the stated fixed timing and first-order dynamics.
For two bounding survivals a < b, maximize b^k − a^k on positive integer
delays k only under equal absolute measurement error and equal sample
cost. The continuous optimum is log(log(a)/log(b)) / log(b/a).
Evaluate the adjacent integers. Timing uncertainty, an unknown observation
filter or unequal costs would require a different design. The proposed
sample is optional and does not authorize a paid experiment.

## Independent inputs and work selection

Use `python -m simplified_flight.motor_study` for the frozen journals.
Pass `--observations` to supply matched normalized excitation intervals.
Each row records body_id, muscle, source, preparation, load, instrument,
identity_evidence, observable (normalized_excitation), dt_s, zero
initial_excitation, events (a one and a recorded silent interval),
at_event and tail intervals. Supply the same data under `--excitation`
to `pitch_session`. Separate preparations and loads. The declared cell
identity and calibration need primary evidence. The loader cannot confer
biological validity. Test a separate two-spike record against the
prediction without readjusting the gain.

A `--study` JSON can price alternative routes to one such matched observation.
It declares load, instrument, cost_unit and a remaining_screen_cost if
limited. Its animals each supply one joint row under the matching context
printed in the result, an animal ID, comparable routes and available
screens. Each screen contains its prospective discrete outcome and cost.
Every cost includes preparation, compile, acquire, rent, retries and
analysis in the common unit. A route includes the cost of recovery from
inconclusive attempts. After an actual screen, append the test, outcome
and cost under observed. Only a prospectively chosen test can be appended.
Condition on that result and recompute the next decision. The empirical
distribution requires comparable independent preparations. Unsupported
outcomes and missing prices cannot justify purchasing another screen.
The software does not predict odds from the two flight traces.

## Recorded interval

For a readout restricted to ticks 0 through H−1, subtract
g Σ_i d^(H−t_i) q^(n−1−i) from the right side of the time sum identity
with i indexed from zero. This is the unobserved residual. The two
exposures must share the same recorded H. Recover it from the prior
afferent result tied to the same sustained recordings. Never end a
trace at the last event of the selected cell.

The finite polynomial P=(1−d)(A_plus−A_minus)/g can have extrema at
interior gains. Group coefficients by d power and test their signs in
the Bernstein basis of q. If the leading sign is uniform, at most two
sign changes remain for each q, and the simple root at d=1 has the
same derivative sign as the leading term, exactly one interior root
exists for each q. The implementation abstains outside this certificate.
Bisect the two uniform signs over the entire q interval with integer
coefficients at dyadic d. For a quadratic check the vertex as well as the
endpoints. For higher degrees use an exact Sturm sequence if the
Bernstein bound is inconclusive. The right boundary q=1 only represents
a limiting sign for a vanishing pulse. At zero gain both traces are zero.
The optional impulse samples distinguish conditional decay regimes at
the specified readout horizon. Neither horizon measures physical force.

## Multiple samples in one silent tail

A single time cannot check whether a proposed decay law is adequate.
An imprecise peak can also hide information carried by the ratio between
two later observations. Use every pair of measured lags from the same
cell, with lag zero for the rested event. If Lᵢ ≤ g dⁱ ≤ Uᵢ is required,
then for j > i,

    Lⱼ ≤ Uᵢ d^(j−i)    and    Lᵢ d^(j−i) ≤ Uⱼ.

When d is positive these inequalities give all pairwise intersections
of the allowed gain intervals. Intervals on a line have a common point
if every pair overlaps. At zero survival every positive lag must allow
zero. Intersect the resulting survival ranges across cells driving the
same muscle. Their event gains remain separate. Compare the rational
powers exactly before rounding the surviving interval out to binary64.
If one gain can no longer explain all lags, reject the model for these
data. The reported gain and survival projections still form an outer
box. A joint lower or upper endpoint can be unattainable and cannot be
assumed to bound the motion of the lever.

For example, a peak known only to lie in [0,1] followed by 1/8 then
1/16 identifies d = 1/2 and g = 1/4. A rise from 1/8 to 1/4 is
impossible in silence. A third observation of 1/64 after 1/8, 1/16
has a different decay ratio and is also excluded. These cases are
arithmetic controls without animal data. When a sign follows from
the calibrated box, the study reports it separately for the finite
record and the complete silent tail. The timing check spans all saved
ticks, including the silent period after the last event.
