# Can passive VS–DN mixing create a first spike?

[Voltage histories](ACTIVE.md) · [code](../../simplified_flight/passive_vs_gap.py)

Consider the precise discrete model in which a passive operator mixes
the prepared voltages of a set of VS and DNp22 neurons before threshold.
Every receiving row is an arbitrary convex combination within its
component, independently at each tick. This includes absence of coupling,
any partial mixing and implicit diffusion by passive gap junctions with
positive capacitances. It omits any new current source, spike-dependent
electrical transfer, active dendrites, and continuous intratick coupling.
Chemical anatomy cannot supply the electrical weights.

Let q(t) be the stored uncoupled prepare voltage, z(t) the coupled
pre-mixing voltage, u(t) its convex combination. Through the first spike
all external events, incoming graded transmitter release and conductances
are unchanged. The trial has no graded outputs from the coupled cells.
Each cell's ionic current trace is unchanged. The voltage update is
affine in u because only postsynaptic driving force varies. Thus

    z_i(t+1) = q_i(t+1) + f_i(t) [u_i(t) − q_i(t)]
    f_i(t) = A [1 − sum_r (1 − exp(−dt g_ir(t)))].

DNp22 has f=A. For each VS receptor route r the conductance is at most
its number of contacts times its maximum per-contact rate, by positivity
and normalization of release and receptor filters. Use 1−exp(−x) ≤ min(1,x)
for x ≥ 0. Allow negative slopes if the bounds require them.
The uncoupled trace falls within each enclosure because identity mixing
is admissible. With l and h the component minimum lower and maximum upper
bound at t, the displacement interval [l−q_i,h−q_i] contains zero.
Multiplication by f in [f_min,A] therefore gives minimum
min(A(l−q_i),f_min(h−q_i)) and maximum max(A(h−q_i),f_min(l−q_i)).
Start with the recorded row at tick zero. Round enclosure operations
outward on the worker. This tests a mathematical comparison driven by
the recorded FP64 rows. It does not bound unrelated solver roundoff.

Test one component of all VS and DNp22, components by annotated side if
all side labels are available, and isolated single VS–DNp22 pairs.
An upper bound at or below −45 mV excludes a first strict crossing.
The first larger bound is inconclusive. Never classify it as a predicted
spike or rely on a post-crossing continuation of the inequality.

## Enclosure results and one fixed-pair refinement

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/51996901193).
The minimum bound on f over all 20 cells was 0.23691247.
Every mixing matrix in the stated model is excluded from causing a
first spike on nine histories. For each row the number below is the
largest upper voltage in mV over three films. A bound above threshold
marks an open test, including if its maximum occurs after the first
unexcluded tick.

| Background | Unclear | Arbitrary 20-cell mixing | Arbitrary left only | Arbitrary right only |
| --- | --- | ---: | ---: | ---: |
| Sham | + | −43.2630 (open) | −49.6226 | −44.6219 (open) |
| Sham | − | −47.2134 | −47.2185 | −49.4721 |
| Heat | + | −46.2073 | −50.7458 | −46.2610 |
| Heat | − | −47.8654 | −50.1179 | −48.7145 |

The first enclosure also rules out all but 18 of 36 single VS–DNp22
connections per unresolved film. Refine only those combinations.
For an isolated equal-capacitance pair exchanging charge at a fixed
conductance, the exact gap-only step has symmetric off-diagonal
fraction a in [0,1/2]. No anatomical pairing or best a is selected.
Use the confirmed nonnegative slopes. For deviations from the uncoupled
trace the VS update before slope multiplication is

    u' = (1−a) u + a (v + q_DN − q_VS)

and conversely for the DN deviation v. Upper deviations suffice by
monotonicity. Bound the affine expression at both ends of each a
interval and use the higher slope for a positive result, lower for
a negative result. Subdivide only where the envelope admits threshold.
If a single fixed midpoint remains inconclusive, stop the refinement
for that pair. This is a subset of the previous family and does not
decide arbitrary network mixing for the unresolved histories.

## Fixed-pair result

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/51997300090) · [archive](https://github.com/TryDotAtwo/mukha/releases/tag/passive-and-torque-20261226)

Every previously unresolved isolated pair now has an upper bound below
threshold across the entire fixed exchange interval. Per film, the 18
open pairs required 108 accepted intervals altogether. The least
negative upper bound was −45.07974848 mV. This quantifies an exclusion
for any isolated equal-capacitance link in this model with these inputs.
The three unrestricted multi-cell cases above remain undecided. There
is no free tonic current, active channel or added flight-state input.
The result cannot establish the absence of electrical coupling in flies.
