# What load does the throttle attachment carry?

[Earlier gap measurement](PAD.md) · [Physics diagnostic](../../simplified_flight/grip_loads.py)

A tiny separation at the two anchor points establishes a positional
constraint. It cannot distinguish a push against a flat pad from an
attachment pulling on the pad. If these motions require tension, keeping
the identical pad motion by a frictional point on the slider's near
face alone is impossible. This result would motivate a physical restraint
or a measured finite adhesive interface, without fitting its capacity
to a successful launch. It cannot decide whether a particular tarsus
can grip a real lever.

Use the archived grip positions and body-frame acceleration. For the
single translational degree of freedom, index x before each step. With
vᵢ = (xᵢ − xᵢ₋₁)/h the [Euler update](https://github.com/google-deepmind/mujoco/blob/3.14.0/src/engine/engine_forward.c#L1384-L1466)
for an unloaded armature and implicit joint damping gives the axial
reaction on the slider in model force units,

    Fᵢ = m ((vᵢ₊₁ − vᵢ)/h − axis · gᵢ) + k (xᵢ − xₛ) + c vᵢ₊₁.

Take constants from the assembled model. Exclude the first sample of each
branch with unknown starting velocity and positions at or outside a stop.
Index the acceleration by the held vehicle step. Apply this inversion
to all saved chemistry and mechanical branches. No new neural trials.

The inversion lacks transverse forces. For the primary no_current
recording replay its waiting and cue windows through the actual
mechanical solver. Read [the three equality components](https://github.com/google-deepmind/mujoco/blob/3.14.0/src/engine/engine_core_constraint.c#L580-L594)
on the solved interval, with the sign for the slider at site 2.
Compare their projection with the generalized constraint force and
the recovered axial load on the same trajectory. Report the worst
position discrepancy from the earlier archive. Require a negative
load which exceeds both observed discrepancies in magnitude, with
negative readings in all three calculations. Report shear and duration
separately. This is a numerical consistency criterion, not a measured
biological limit. The movements use fixed commands and accelerations.

## Load observed

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52442992774) · [All phases and both methods](../../reports/grip_loads.json)

All 16 archived intervals have both signs. No included sample had an
active travel stop. The first step of each interval is omitted.
Each entry below is the minimum axial reaction on the slider inferred
from the corresponding recorded positions in model force units.

| Assignment | Waiting | Display | Dark | No new left events |
|---|---:|---:|---:|---:|
| no_current | -0.366737 | -0.033613 | -0.027105 | -0.057128 |
| per_cell | -0.373655 | -0.024505 | -0.029429 | -0.052158 |
| unclear_excitatory | -0.212796 | -0.172869 | -0.091852 | -0.059246 |
| unclear_inhibitory | -0.346572 | -0.052554 | -0.052554 | -0.056322 |

On the new mechanical replay of no_current, before the cue the peak
pull was 0.366737, peak push 2.486097 and peak transverse force 3.950380.
Force pulled the slider for 2,198 of 19,999 evaluated intervals,
up to 22.6 ms continuously. After the cue the peak pull was 0.027117
and peak shear 0.773340. Pull occurred in 153 of 3,499 intervals.
The disagreement between signed projection and slider generalized
constraint force never exceeded 2.23 × 10⁻¹⁶. The recovered and
measured axial reactions on this same trajectory differed by at most
5.43 × 10⁻¹².

The new replay **did not reproduce the archived trajectory exactly**.
Maximum absolute slider deviations were 0.001237 mm before and
0.000997 mm after the cue, rounded upwards. The extraction method is
checked on the new trajectory. The new shear and force timings do not
belong to the earlier archive. Both approaches give the same exclusion.

A single flat, near-side pad providing compressive normal force and
in-plane friction cannot produce the recorded axial loading. A two-sided
mechanical fixture or an actual adhesive contact would have different
boundary conditions. The original [tarsal chain](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml#L222-L247)
does not have active tarsal joints. A permanent attachment supplies
no evidence of grasp acquisition. No force threshold, motor gain or
contact parameter has been fitted to this result.
