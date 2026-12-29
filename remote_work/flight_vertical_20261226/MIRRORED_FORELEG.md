# Can a muscle-driven foreleg operate both faces of the passive stick?

The pinned [source model](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml)
has actuated left foreleg muscles and a locked right leg. For the femur,
tibia and first tarsus landmarks, the source left hinge interval covers
approximately 41–154 degrees of opening. The old right torque joint spans
approximately 159–170 degrees. A direct copy of tendon properties onto the
old right pose would extrapolate beyond the left joint interval.

Use the explicit mirrored_muscles option of the ordinary Cockpit and the
same passive pitch preparation. Reflect the whole left serial chain in
thorax coordinates, including attachment points on the thorax, axes,
inertia frames, meshes, muscles, tendon paths and keyframe. For S =
diag(1,−1,1), points transform by S, hinge axes by −S and rotations by SRS.
This is a hypothesis of bilateral symmetry. It sacrifices the original
unactuated right geometry. No biological equivalence between sides, muscle
gains or absolute forces is inferred.

Use both [sustained histories](PITCH_CROSSED.md) unchanged. No pose-specific
joint shift, added centering spring, commanded lever or altered contact
geometry. At the same prepared state compare the original right extensor
activation, its complete removal and delivery of that same envelope to the
opposite muscle. The last is a diagnostic positive control only. Repeat
with the fork contact removed. Compare joints and tendon lengths at matched
left/right coordinates and check continuation after the first active
vehicle interval. Record the measured opening, exact fork contact, applied
command and change in absolute error from silent.

Two-way mechanical access requires actual applied changes of opposite signs
and no effect with the contact removed. Report negative results at either
pose. Activation is imposed from the archive, so even success establishes
only physical reachability. The silent antagonists, proprioception,
induction and control after ten seconds remain separate questions.
