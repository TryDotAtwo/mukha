# Motion transfer of the right T1 claw observation

The [ordered histories](CLAW_HISTORY.md) contradict a monotone angle
response followed only by two positive stages on many exported traces.
The [protocol split](../../reports/feco_protocol_partition.json) reserved
swing motion for assessment. The X-branch swing recording has 74
frame-averaged angles for each of two clusters under ten file-local
fly numbers. Faster changes and the initial angle were inspected to
design this comparison. Neither stimulus nor recording was chosen on
evidence of good fit. The existing club and hook analysis asked a
different question. This is a transfer to another stimulus in an
already published dataset. Independent animals are not established.

## Frozen comparison

Before reading the X-branch swing fluorescence for this comparison,
fit both orders of the X-branch ramps and predict swing fluorescence
using only the tracked angle. Keep all measured angles, including
positions above 180°. Use the continuous finite prefix for each ramp
and every complete swing trace. Record unmatched samples. Each fly
label and each order have equal weight. Use ΔF/F as exported, without
per-trial gain, offset, onset correction, peak normalization or an
initial fluorescence supplied at prediction time.

Model a possible derivative or adaptive contribution with just one
extra state per branch. This is a hypothesis about optical signals.
It does not identify a new time constant of a tendon, neuron or
molecule. Let x be the positive part of angle minus 90° in extension,
or of 90° minus angle in flexion, referring to this camera. Compare

    static input       A + B x
    history input      A + B x + C h
    h[n] = ρ h[n−1] + x[n] − x[n−1].

B and C are nonnegative. The history term is a relaxing displacement
from a moving reference. It can have either sign and can go below
the fluorescence baseline. Initialize both at constant first angle
before the recording. The observation uses a causal, unit-mass
sampled double exponential with 30 and 300 ms constants, shared
by both alternatives [as in Dallmann](CLAW_HISTORY.md). Use
the actual sample period 1/8.01 s and infinite support. This
removes the dependence of earlier outputs on the future record
length in the MATLAB linspace convention. The resulting change
from the original finite-record kernel is deliberate.

Estimate ρ from the partial one-step regression of measured y[n]
on y[n−1], controlling for 1, u[n] and u[n]−u[n−1], with u the
filtered x. The true noise-free recurrence lies in this span by
linearity and the common steady initial condition. Constrain the
single coefficient to [0,1] by projection, the range from immediate
loss to perfect persistence. Measurement noise and between-animal
variation can bias this estimate. Fix it before estimating A, B, C
by free-running least squares on the ramp trials. No swing response
enters the recursion. A zero C makes ρ immaterial. At inference the
internal state must resume in place when a trajectory is partitioned.

The primary score is the equal-fly mean squared error of the mean of
the two X-cluster signals. This avoids tracking an individual cluster
between protocols. Compare history to static, the constant ramp
mean and a separate calibrated scalar prediction using the published
[Dallmann polynomial](https://github.com/chrisjdallmann/feco-inhibition/blob/e1233f4a987c532c9f1ab42273af21a0a6a50393/code/utils/imaging_predict_gcamp.m)
centred at 90° in this preparation. Use one nonnegative scale and
intercept for this last, aggregate control. Additionally score the
complete pair of traces using the ramp labels, and the smaller error
of the two whole-trace permutations per fly. The latter only sets
an optimistic error under uncertain correspondence. Do not swap
individual frames or use this assignment to control motion.

Advance a history hypothesis for the **population observation**
only if its primary loss is lower than all three controls, and
if the paired error is also smaller than static under both label
conventions. Give the number of improved flies and the range of
mean loss differences on omitting any one fly. A change of sign
under omission leaves a fragile result. No outcome authorizes a
membrane current or a full graph experiment. The latter still
needs a matched response of an identified sensory neuron.

The forecast for 740 fly-frames used only ramp fluorescence and angle
measurements. Its SHA-256 before opening the swing fluorescence was
`4ac37b67618039c5600a7415093a36d22fc506975a874c11e5fbbff5da8563b2`.
