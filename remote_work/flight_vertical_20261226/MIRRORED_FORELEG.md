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

## Result

[Run 52425092574](https://github.com/TryDotAtwo/mukha/actions/runs/52425092574) ·
[code](https://github.com/TryDotAtwo/mukha/blob/308927953da26f423d592eaf74b20e7d96eea416/simplified_flight/mirrored_foreleg_replay.py) ·
[arrays and plot](https://github.com/TryDotAtwo/mukha/releases/tag/pitch-muscle-20261229)

Values relative to the silent arm at the same start. The listed command
is the signed extremum of the change in **applied** pitch. Error is
absolute pitch in degrees, so a negative change is helpful.

| Pose | Activation target | Peak command Δ | Final error Δ | Mean error Δ |
|---|---|---:|---:|---:|
| −12° | Extensor as recorded | 0.432528 | -0.190334 | -0.035709 |
| −12° | Flexor substitution | -0.685320 | 0.272330 | 0.048706 |
| +12° | Extensor as recorded | 0.965443 | 0.226283 | 0.032964 |
| +12° | Flexor substitution | -0.550498 | -0.089670 | -0.010600 |

The two directions are physically accessible. The archived right extensor
drive increases applied pitch at both poses. The reversed effect requires
the artificial flexor control. The +12° extensor trial reached the
command limit of 1. The silent mechanism itself applies pitch in
[−0.02367, −0.00857] and [+0.03316, +0.05252], respectively. Absolute
performance and a same-pose intervention are different quantities.
Disconnected arms have zero fork forces and exactly zero applied changes.

Across 15 paired tendons the largest absolute path length difference in
the reflected comparison was 5.0e−16 mm, with joint origin components
within 4.5e−16 mm. The restored body and bench traces matched byte for
byte from neural ticks 1350 (−12°) and 1950 (+12°). This covers replay
continuation in the same process. No live nervous system was restored.
The extensor envelope still uses the engineering twitch model. The
orientation and opening differ from the original torque rig, so the
earlier retinal and proprioceptive histories cannot stand in for a new
closed-loop run.

The NPZ body columns are tick (0.1 ms), extensor, flexor, opening in
radians, front and rear fork normal force in model units, stick angle
in radians and pitch command. Craft columns are completed step (5 ms),
applied pitch, pitch in radians and angular velocity in radians per second.
