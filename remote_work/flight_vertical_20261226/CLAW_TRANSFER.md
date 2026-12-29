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

## Transfer result

[Prediction](../../simplified_flight/claw_swing_predict.py) ·
[Held protocol scoring](../../simplified_flight/claw_swing_score.py) ·
[Forecast and per-fly losses](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/2e74dd1d3bc4c6829d420bf5909bc6efe10a88ee/flight/claw-swing-20261229)

Training uses 20 fly-order records. The two final missing angles in
one trial are omitted for both clusters. The calibrated history poles
are 0.997708 in extension and 0.993819 in flexion per recorded frame.
Both improve ramp fits, from 0.422 to 0.399 and 0.218 to 0.200
mean squared error respectively. Their long apparent time scales
can also absorb systematic differences among recordings.

The prespecified test fails. The history model beats the static and
polynomial controls in the primary comparison but loses to the
constant even after omitting any single fly. Label inversion over the
whole record helps both models for every swing fly. Under that
optimistic assignment their small difference is sensitive to removing
a fly. Populations and timing must remain separate questions.

| MSE in exported ΔF/F | History | Static | Polynomial | Constant |
|---|---:|---:|---:|---:|
| Two-cluster mean | 0.15230 | 0.18713 | 0.50609 | 0.07312 |
| Fixed labels | 2.60931 | 2.36327 | | |
| Better whole-trace assignment | 0.36612 | 0.36160 | | |

All 20 [stateful](../../simplified_flight/claw_calcium.py) optical
sequences resumed byte for byte at the steepest preferred motion.
These are states at the recording cadence. No conversion to a
peripheral current or a simulated axon identity has been made.

## Diagnostic after opening swing

The error of the per-fly time means alone accounts for 0.12240 of
0.15230. The [fluorescence methods on p. e4](https://faculty.washington.edu/tuthill/docs/mamiya_2018.pdf#page=20)
define the trial reference using its lowest mean over ten frames.
One normalization across distinct stimulus protocols is suspect.
Check the reference of each archived row, allowing for averaging
after trial processing. Re-express each *predicted* branch relative
to its own lowest mean of 1 + y over ten frames. Apply this only
after finishing the trace. Recheck the aggregate and full-trace
losses independently. For a separate best-case error bound, allow
a different positive constant multiplier on 1 + y for each branch
and fly. Use the scalar projection and allow either permutation.
This bound uses the test responses, so it cannot be a predictive score.
The original transfer verdict stands regardless of either result.

[Diagnostic](../../simplified_flight/claw_swing_baseline.py) · [Processed errors](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/8d8c2dc217c8d14013e63246dfdb9230009fe2d0/flight/claw-reference-20261229)

The published swing rows have lowest ten-frame means from 0.01552
to 0.12523 in ΔF/F. A trace normalized by that rule exactly once
would have minimum ten-frame mean zero. Averaging after separate
normalizations could contribute. The trial-specific reference cannot
be recovered exactly from these exported traces.

Using the ten-frame reference on each predicted trace gives aggregate
MSE 0.31262 for history and 0.12973 for static. In the optimistic
branch comparison the losses are 0.63954 and 0.28477. Even fitting
one multiplier per branch on the swing responses themselves leaves
best paired errors of 0.08421 and 0.05645. The latter two are only
algebraic floors within this family. The normalization matters but
does not justify choosing the adaptation state. Keep both the
failed candidate and the ambiguity about which cell is measured.
Obtain synchronized angle, fluorescence and reference before averaging
repeats, plus a response from the corresponding identified unit,
before inferring a spiking input.

Run in order with the original [recordings](https://faculty.washington.edu/tuthill/docs/Mamiya2018Data.zip).
Use the hash printed by the predictor. The scorer reads an already
written forecast, with no parameter updates.

```sh
python -m simplified_flight.claw_swing_predict Mamiya2018Data.zip predictions.json
python -m simplified_flight.claw_swing_score Mamiya2018Data.zip predictions.json "$FORECAST_SHA256" score.json
python -m simplified_flight.claw_swing_baseline Mamiya2018Data.zip predictions.json score.json baseline.json
```
