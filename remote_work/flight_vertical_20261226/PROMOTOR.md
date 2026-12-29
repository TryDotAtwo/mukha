# Can the unresolved promotor paths share a scalar?

## Test fixed before measurement

The [FANC appendix, Fig. A2](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=15)
supports a group of four axons and two likely muscles. It does not give
a unique fiber assignment for each MaleCNS unit. We use the T1 DProN nerve,
curated label and candidate soma side. Group labels are annotations only.
The [FlyMimic model](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml)
represents these two muscles as three paths. The right side is mirrored.

Use every recorded DProN event at both matched poses. At a common
side/time evaluate one state even for simultaneous emissions. Hold the
other nerve-compatible outputs to the archived engineering law, use
held muscle integration, and keep the unresolved paths at rest throughout.
Use the state after integrating the emission tick because current
activation precedes its update. No earlier alternate muscle decisions
are propagated. The first event is distinguished from subsequent
conditional states. No flight outcome enters the comparison.

In scratch copies of the same state take the difference between normalized
activations 1 and 0 on each path independently. These are coordinates
of the model's active force term at fixed pose and velocity. No neuron
is assumed to deliver either endpoint. A common direction with unknown
positive scales requires collinearity. Nonzero determinant of the three
vectors in coxa roll, yaw, pitch rules that out for the evaluated model.
Compute that determinant exactly on returned doubles and expose the
ratio to the sum of absolute terms to reveal cancellation. A zero
determinant alone does not establish interchangeability.

Also report incremental toe-center acceleration relative to the pad
center along the front fork normal on the right and the slider axis
on the left in mm/s². A common sign tests the weaker directional claim.
Velocity terms cancel at fixed state. Free acceleration uses the mass
matrix before constraints, so linear superposition applies. Constrained
values report only the two endpoints including solver effects.
Neither readout establishes an actual applied command, allows selection
of a mapping, or measures spike-to-force gain. A failure to pool calls
for unit-resolved identification of recruitment or joint torque.

## Result at archived event times

[Run 52444383970](https://github.com/TryDotAtwo/mukha/actions/runs/52444383970)
used [this code](../../simplified_flight/promotor.py).
The [observations](../../reports/promotor.json) retain all first-event
vectors, ranges and counts. The event-wise file is promotor_detail.json
in the run. The bracket measures acceleration differences in mm/s² over
all recorded states and all three endpoint interventions.

| Initial pitch | Side | Emissions | Distinct side/ticks | Rank three | Free | With constraints |
|---|---|---:|---:|---:|---:|---:|
| −12° | Right | 30 | 30 | 30 | 579 to 2888 | 269 to 2706 |
| −12° | Left | 31 | 31 | 31 | 892 to 3396 | 315 to 3124 |
| +12° | Right | 36 | 35 | 35 | 422 to 2698 | 181 to 2535 |
| +12° | Left | 37 | 35 | 35 | 919 to 2848 | 675 to 2579 |

All three paths added positive tension at each of the 131 states. The
smallest absolute determinant relative to the sum of absolute terms
was 0.345. A positive nonzero mixture of the instantaneous free effects
therefore has a positive projection, conditional on these poses. A
finite movement with feedback, changing contacts, and a sequence of
changes in muscle activation is outside this argument.

The first right emission is body 802072 in both histories, measured at
post-step ticks 1102 and 1126. At −12° the roll components are +0.07945,
−0.16003 and −0.81922 in model torque units. At +12° the signs are
the same. A single shared force multiplier loses the distinction.
In order of the two tergopleural paths and the pleural path, roll
divided by yaw at −12° is −0.257, +0.413, +1.109 for this event.
A two-axis observation on a matched preparation could discriminate
pure alternatives if its error excludes the other directions. For
co-recruitment resolve all three torque components or identify the
individual motor endings. Unknown side and model geometry still
require independent checks. No decoder weights were changed.
