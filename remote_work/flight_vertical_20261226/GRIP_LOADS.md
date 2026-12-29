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
