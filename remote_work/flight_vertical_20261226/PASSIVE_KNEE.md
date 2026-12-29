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
