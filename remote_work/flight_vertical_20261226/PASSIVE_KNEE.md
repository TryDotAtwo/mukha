# Passive constraint before motor calibration

A flight trajectory conflates conversion of spikes to force with the
load opposing movement. Test the existing mirrored right T1 knee in
isolation against the **passive** experiment of [this adult fly
study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12324252/), Fig. 3C,
Table 1 and equations 2, 3, 10 and 16. The data are from tethered females
with motor neurons inhibited. Use the prothoracic Ext–Flex column, all
subjects in the plotted group. The graph, signs, lever and actuator
gains will not be adjusted using this comparison.

## Measured quantities and units

Use the red median and blue quartiles in the left column of Fig. 3C
from [the August 2025 manuscript](https://pmc-oa-opendata.s3.amazonaws.com/PMC12324252.2/PMC12324252.2.pdf#page=42).
Extract the vector coordinates of the equilibrium angle and stiffness
and give a reading range from line widths. The box is a descriptive
middle half of the sample, not a confidence band or a population bound.
The stiffness and rest angle marginals do not identify their joint law.
Compare the slope with the printed median 1.7 × 10⁻⁸ for T1. Interpret
it as mN m per degree following Fig. 3B. The table omits a length unit
and the discussion also prints N m per degree. Report the scale check
from the stated load and moment arm. Keep the alternative factor of
1,000 explicit.

Use [NeuroMechFly units](https://neuromechfly.org/2.1.1/tutorials/1b_advanced_model_composition/)
as an explicit assumption for the pinned FlyMimic XML. A gram,
millimetre and second give a model torque unit of 10⁻⁹ N m. The pinned
leg segment lengths, masses and gravity provide a separate scale check.

## Comparison fixed before evaluating the model

Build the ordinary mirrored cockpit with held muscles and no extra
knee spring. Hold the surrounding links still in the source pose.
Impose the observed anatomical angles at zero speed, without gravity
or contact contributions to the measured internal torque. Include
passive muscle tension and passive joint forces. First set activation to
zero, then report the sensitivity to the operating floor from the same
model. Ignore constraint impulses, limits and actuators elsewhere in
the rig. Report unsupported angles without extrapolation.

Use the angle between the two **forward** unit segment vectors for
Eq. 10. This is the supplement of the cockpit's opening angle. Evaluate
the opening convention too, to expose ambiguity of angle direction.
Convert the hinge moment by virtual work, dividing by the derivative of
the measured angle with respect to the hinge coordinate. This represents
pure loading along the angle axis. It cannot reconstruct the full weight
vector or the other degrees of freedom in each fly.

At the measured equilibrium quartiles check for opposing restoring
torques and compute the secant stiffness between them. At the median
report residual torque. If a stable zero is bracketed, report its angle.
Compare the secant to the measured stiffness quartiles including graphical
uncertainty. An outlying result is evidence against treating this model
as a typical passive knee under these assumptions. Overlap alone would
not establish agreement with individual flies or identify a twitch.
Use both angle conventions and the two activation conditions without
choosing whichever gives a more favorable result.

## Static result

[Reader and body command](../../simplified_flight/t1_passive.py) ·
[Results](../../reports/t1_passive.json)

The T1 group is labelled n = 9. The vector median stiffness is
1.744 × 10⁻⁸ mN m per degree. Its line-width range of 1.556 to
1.931 × 10⁻⁸ covers the table value. The blue lines span 0.950 to
2.538 × 10⁻⁸. Including stroke and calibration widths extends the
outside endpoints to 0.762 and 2.725 × 10⁻⁸. These are readings from
the plot, with the interpretation of the blue lines supplied by its
caption. No raw paired angle and stiffness measurements were used.

For a 0.19 mg load and the 452.4 + 571.4 µm nominal distal segments,
the maximum lever estimate is 1.91 × 10⁻⁹ N m. At ten degrees the
Fig. 3 scale gives 1.7 × 10⁻¹⁰ N m, consistent with the paper's
order of magnitude for that example. The other printed scale gives
1.7 × 10⁻⁷ N m, about 89 times the nominal load estimate. The latter
is a dimensional sensitivity, not a fit. Under the g and mm convention
the model femur is 12.483 µg and its tibia is 4.515 µg.

Define F and Ti as the forward unit segments in equations 2 and 3.
Use both unit vectors in equation 10 so that the angle is length
independent. With hinge axis h and angle ψ between the segments,
dψ/dq = h · (F × Ti) / |F × Ti|. The restoring moment conjugate to ψ
is the generalized moment divided by this derivative. Equation 16 uses
the opposite normal for loading. Positive stiffness here means decreasing
internal moment with increasing angle.

The equilibrium strokes read 33.29°, 47.70° and 62.09°. The modeled
secant across the outer two at zero activation is 2.23 × 10⁻¹⁰ mN m
per degree, **1.31%** of the printed median. The existing excitation
floor gives 1.50%. The sign reverses at 61.96° and 61.17°, respectively,
for the centreline endpoints. At the four extreme combinations of stroke
positions the largest measured secant is 5.44 × 10⁻¹⁰. These endpoint
tests are not a continuous bound. For the alternative opening convention
the joint cannot reach even the most permissive lower stroke. No secant
was assigned there.

This is a conditional discrepancy with the assumed population spring,
not a paired regression for one fly. A crossing in the range of rest
angles cannot establish the right resistance to motion. The native
knee lacks a separate joint spring and relies on the passive muscle
forces. We have not changed the existing simulation.

```sh
python -m simplified_flight.t1_passive figure spring-v2.pdf > fig.json
python -m simplified_flight.t1_passive body fig.json resources
```

## Does the discrepancy matter where the stick is loaded?

Use all previously recorded coupled silent and extensor trajectories,
both initial tilts, from the [mirrored replay](MIRRORED_FORELEG.md).
At each face with strictly positive normal force take the first loaded
sample, the peak force and the two extrema of observed opening. Report
also the number of loaded samples. At these fixed angles compare the
passive component alone with a hypothetical restoring spring drawn from
the **outer** graphical ranges above, including reading uncertainty.
Report both angle conventions. Restrict each candidate to the paper's
described ±40° linear region about its own rest angle. If some candidates
are outside their stated domain, do not treat a conditional sign as
universal. A spring based on the two marginal medians is an illustrative
case, not an observed animal. A discrepancy between passive moments at
the same pose says nothing by itself about net muscle torque, normal
force, or the outcome of a trajectory after changing the physics.

### Loaded poses

[Loaded samples](../../reports/t1_loaded.json) ·
[Sampling and force conventions](../../simplified_flight/t1_loaded.py)

| Start | Drive | Face | Loaded samples | Opening at peak normal force | Model passive nN m | Reference spring nN m |
|---:|---|---|---:|---:|---:|---:|
| +12° | silent | front | 40 | 118.1° | −0.000042 | 0.242 |
| +12° | archived | front | 112 | 118.3° | −0.000331 | 0.238 |
| −12° | silent | rear | 33 | 117.8° | 0.000307 | 0.247 |
| −12° | archived | front | 34 | 120.9° | −0.002268 | 0.193 |
| −12° | archived | rear | 20 | 117.8° | 0.000309 | 0.247 |

Moments are positive toward greater opening. For the forward-vector
convention, the sign of the marginal-median spring opposes the original
model at each front peak. Yet **both signs remain possible** in the outer
box at every sampled pose. The original histories were generated with
the historical integration algorithm. This comparison uses only static
landmarks and contact locations from those histories. With the alternate
angle convention every sampled pose lies outside the specified spring
domain. The next observation for a sign decision is the zero-load rest
angle of the same knee. It determines which side of neutral each pose
is on, independently of positive stiffness.

```sh
python -m simplified_flight.t1_loaded pitch-muscle.zip resources
```

## Conditional change of the physical law

At the same mounted instrument positions, replace only the two right
tibial muscles' passive biases by the total elastic moment of the
published marginal-median spring, using the forward-vector definition.
Keep their active force law and the existing velocity dependence, inertia
and damping. The spring must derive from local potential energy, with no
access to tilt, desired commands, task progress or contact outcomes.
Use it during the existing bench settlement and the entire subsequent
episode. Keep the old default and require an explicit profile for the
sensitivity. A snapshot belongs to its own law. Stop at the first angle
outside ±40° around the specified rest angle. Never move the instrument
to compensate for the changed posture.

Compare the two existing mirrored poses with the held integrator, silent
and with the unchanged recorded extensor excitation. Replay is conditional
on the historical inputs. This is a mechanical test without new neural
simulation. Measure pre-drive pitch command, contact and applied change
relative to the silent branch under each law. Verify that the commanded
drive affects the lever through contact, or that no such effect can
be measured. Check the moment in the actual mounted model, then a
snapshot continuation on the modified path. The two marginal medians
define a sensitivity case only. No animal is known to have that pair.
A changed effect would make the earlier mechanical conclusion conditional
on the passive law. An unchanged effect would not validate that law.

## Fixed mount outcome

[Physical law](../../simplified_flight/t1_spring.py) ·
[Runner](../../simplified_flight/t1_passive_replay.py) ·
[Summary](../../reports/t1_passive_replay.json) ·
[Traces](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/35b700069b4d6d1816d23c2e7f656d0b851849e7/flight/knee-20261229)

The molecular pitch command accepts `--t1-passive published-median`.
The omitted option retains the source law. The former turns off only
the passive bias of the two monoarticular muscles and uses the negative
hinge derivative of K(ψ−ψ₀)²/2. It uses ψ₀ = 47.697° and K = 0.97403
model torque units per radian. The additional analytical moment is
calculated and cleared on each mechanical evaluation. Other active
and passive parameters remain fixed. Placement used the same original
author pose before the change of law at the start of bench settlement.

| Start | Applied change with original bias | With reference spring | Loaded samples, front/rear, original → reference |
|---|---:|---:|---|
| +12° | +0.94594 | 0 | 174/0 → 0/0 |
| −12° | +0.42563 | 0 | 34/22 → 0/0 |

The reference knee opens from approximately 132° to over 150° but
never loads the fork during either 350 ms replay. The applied trajectory
is identical to its silent control. Absolute initial commands are
−0.06652 and −0.06898. The stick already moves without motor activity.
This result calls the mechanical interface into question under one
physiology-based alternative. It says nothing about an identified animal.

The landmark-based and hinge-based reference moments differ by less
than 1.05 × 10⁻¹⁶ model units at the two starts. Both models have
identical instrument and active actuator parameters. The reference
rejects the original checkpoint. Continuation of the reference on the
positive tilt from tick 1950 matched both recorded arrays byte for byte.

```sh
python -m simplified_flight.t1_passive_replay pitch-muscle.zip resources held-comparison
```

Before considering a different mounting convention, inspect all
settlement samples, starting at insertion. For each face use its
rotating local coordinates to distinguish crossing the outer plane,
leaving the transverse footprint and penetration. Test the actual mesh
vertices against the solid pad, preserving force and contact distance.
The final command must match the beginning of the archived replay.
This locates the loss without choosing a mounting offset by trial.

### Where the foot goes

[Measurement](../../simplified_flight/t1_fork_setup.py) ·
[All samples summarized](../../reports/t1_fork_setup.json)

The command at the end of settlement exactly matches the initial
replay command at both tilts. On the positive and negative starts the
front face carries its first load at 10.0 and 10.2 ms, the last at
27.3 and 28.0 ms. The foot clears the side of the moving front pad
by 40.2 and 40.9 ms respectively. By the first neural tick its lateral
clearance is 113.54 and 135.63 µm. The rear face never carries a load.
The largest penetration measured on the front face is 5.84 and 6.18 µm
into a 20 µm thick pad. The whole foot never passes beyond either outer
plane at sampled times. Soft contact and substep motion remain limitations.
The peak commands are already +0.598 and +0.618 before any motor history.
This loss occurs during preparation, independently of the neural output.

## Assembly with continuous mechanics

The fixed fixture deliberately retains the earlier mounting coordinates.
It relaxes the free body with its original knee, then switches law at
insertion. That transient could explain the loss. A distinct sensitivity
will use the same conditional knee law throughout free relaxation, mounting,
settlement and use. The source keyframe has ψ = 102.59°, outside the
linear region. Initialize just that coordinate at the unique zero-load
angle of the spring, holding the other source conditions fixed. Refuse
an ambiguous geometric inverse or an excursion beyond the support.
Use the unchanged two-second free relaxation, place the fork from the
resulting anatomy once without tilt or motor data, then retain this one
placement across signs and controls. No search for an offset is allowed.

If the loss was specific to the inconsistent assembly, a persistent
transverse gap may disappear and a recorded motor history may once again
produce a distinct applied trajectory relative to silence. Measure both
of these independently on the existing paired inputs. In particular an
initially loaded fork is not motor control. If contact still disappears,
do not choose new geometries from these outcomes. A different result
would confound the mount and the pre-insertion history. This comparison
cannot determine the actual pose, force or stiffness of a single fly.

### Result with the law applied throughout

[Setup and replay](../../simplified_flight/t1_passive_replay.py) ·
[Measurements](../../reports/t1_continuous.json) · [Traces](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/3b0324863ebc17a10f06219426d0b3e1a08bc801/flight/assembly-and-observer-20261229)

The explicit `--t1-passive published-continuous` option places the
knee at ψ₀ by solving a + b cos Δq + c sin Δq = cos ψ₀ within the
observed joint limits. It requires exactly one regular interior root.
Free relaxation and the whole bench episode then use one and the same
law. It does not replace either previous assembly. The hardware identity
is identical for the two signs. Its fork pivot in model mm is
(1.12801, −0.47109, 2.44815), from the relaxed geometry before the
tilt is supplied. The active continuation from tick 1950 reproduced
both the body and vehicle series exactly.

The transverse projections overlap throughout both **settlements**.
The foot begins each trial clear of both faces. This falsifies the
need for a side exit under this spring. It leaves open how much the
mount or the earlier free relaxation contributes. No conclusion about
a real animal follows from either assembly in isolation.

| Tilt | First drive tick | First different contact tick | First different vehicle step | Largest command difference | Terminal pitch, silent → recorded |
|---:|---:|---:|---:|---:|---:|
| +12° | 1903 | 1916 | 40 | +0.624450 | +12.05874° → +12.20019° |
| −12° | 1309 | 2816 | 58 | +0.030000 | −12.02780° → −12.02701° |

Both peak changes have the **same** sign. At positive tilt the recorded
drive adds front contact at ticks 1916–1952, followed by further front
and rear loads. At negative tilt the recorded branch has no loads at all
after the drive. Its only rear contact at ticks 788–808 is shared with
silence. Silence loads the rear again at 2816–2823 and 2844–2854.
The small positive change there comes from avoiding this later load.
The actual negative-tilt command stays below zero. Comparing only its
absolute sign misses this distinction.

This is conditional on the archived pure-extensor excitations, with
learning disabled and no fresh neural computation. It worsens absolute
terminal error on the positive start and changes the negative start by
less than a thousandth of a degree. A preparation that restores physical
leverage has not demonstrated bidirectional motor control. The
[missing single-unit calibration](FLEXOR_PROBE.md) remains necessary.

```sh
python -m simplified_flight.t1_fork_setup resources setup
python -m simplified_flight.t1_passive_replay --continuous pitch-muscle.zip resources continuous
```

In the archive each continuous NPZ contains the 5,001 setup samples in
the same column order as setup/setup.json, then silent and recorded
arrays. Body columns are tick, extensor, flexor, opening in radians,
front and rear normal forces, stick deflection in radians and pitch
command. Vehicle columns are step, applied pitch command, pitch and
angular velocity (radians and seconds). Tick zero follows settlement.
