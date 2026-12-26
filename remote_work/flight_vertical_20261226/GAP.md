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
