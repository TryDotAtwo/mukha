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
