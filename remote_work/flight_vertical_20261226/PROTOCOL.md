# Opponent input during single-scene pitch

The earlier right-gaze run included all 471 right T4d inputs to VS 10112.
The complementary LPi34 pathway had one graded T5c to LPi34 pair and one
graded LPi34 to VS pair. Determine whether the missing opponent drive is
sufficient to recover a response to negative pitch in the conditional DN.

1. Reproduce the parent VS and LPi 30166 trajectories with the release,
   delay and delivery order of the native run. The point input must have
   remained silent. Use 2e-10 mV absolute tolerance, carried from
   binocular_native_graded. Stop on disagreement.
2. Select every right T4c input to the LPi34 cells projecting to VS 10112.
   Add the missing LPi34 outputs. Keep existing pairs once. Inherit T4d
   release parameters for T4c and the existing LPi34 parameters for
   inhibition. Compare live T4c with resting release under the same tonic
   load. No change to the original T5, T4d or focal LPi connection.
3. Run complementary T5c and T5d population comparisons only if all their
   right source voltages are available. Keep the same added conductances
   when clamping all, direct or opponent inputs. Otherwise report missing
   coverage and the number of unrecorded sources with positive/negative
   peak differences above the parent observation floor. Never reconstruct
   their time series from peak data.
4. The primary window is 120–420 ms. Compare the mean VS voltage to its
   separately run stationary response and pass each scene alone to the
   conditional receiver from the previous experiment. Keep k=0.5, the
   333-tick tonic period, completed 1 ms samples and the original prefix.
   The first unequal event must lead for positive and lag for negative in
   every matched phase to claim a phase-independent signed effect. Also
   count scene-specific sequences of interspike intervals at unknown phase.
   The full post-fork interval is a separate retention-of-pose observation.

This is a replay at measured upstream voltages. A successful perturbation
would nominate a mechanism for a coupled experiment. Failure leaves either
the missing upstream drive or the receiver unresolved. No gain or background
is chosen from these outcomes. No flight or physiological acceptance follows.

## Independent camera and the OFF pathway

The old right-gaze recording has only one time series of each T5 type.
Its missing 545 active T5 traces cannot be inferred from peaks. Use the
other recorded mechanical eye pose to run a new pitch trial with the
same angular schedule. No claim of reconstructing the old pose.

Recover the stock projection and the exact OFF paths from public graph
and eye data. On recorded yaw require matching projected input, 2e-10 mV
maximum absolute error on each available T5 time series and every right
T5c/d contrast peak against the full GPU run. A dormant pathway cannot
pass. Stop on the first threshold crossing in the reduced scope.

Keep the measured optics of the yaw run. Require that rendering with zero
pitch reproduces the original neutral frame of both eyes. Apply the same
pitch angles and rates through PitchBench and CockpitOptics. The intended
observation is the isolated OFF contribution at VS and the same conditional
DN. Give all right T5d → VS and T5c → LPi34 → VS contacts the existing
focal rates, without change to gain or phase. Compare clamping just T5c
or just T5d at resting release under matched tonic load. Preserve exact
identities of the three existing branches, including their individual
kick convention. Apply the same signed-phase and unknown-phase criteria
as above. These are open-loop data and a hypothesis about unmeasured
synapses. The test does not supply an ON response, train or drive motors.

## Identifying the archived special T4d membrane

The original joint parameter file is not present in the public bundle.
Recover the two rates g_max/C and glutamate reversal from positive pitch,
the recorded equilibrium, the known leak and cholinergic reversal. Use the
actual source voltages, causal transmitter delay, and pre-update currents.
Require full rank, positive rates, nonzero voltage excursions and a forward
error at most 2e-10 mV on both calibration and negative pitch without refitting.
If this holds, use the result for a retinal replay on a separate yaw recording.
It constrains the effective simulated membrane, not the fly's absolute g and C.

## Motion through both pathways

Negative pitch in the prior gaze produced exactly zero excursion in 99863.
It cannot validate the identified membrane. Retain the failed excitation
criterion in recover_joint. Freeze the estimates obtained on positive pitch.
Test the actual GPU yaw series of the focal cell and all T4c/d input contrast
peaks and first response ticks before evaluating pitch. If only the focal cell
is still silent, mark its identified transfer unconfirmed and keep the
combined result conditional on that assumption. Stop on numerical disagreement.

Use the identical neutral-pose pitch and T5 series from the successful retinal
test. All outputs are present once. Clamp the ON set, OFF set, direct set, or
opponent set separately at resting release with tonic load unchanged. The
primary outcome remains the sign and first-event criterion during movement
across every receiver phase. The longer window is descriptive.

## Direction in place of final scene

Adapt the existing projector to uniform gray. Use the existing vertical
30° grating moving at 30°/s on the native exposure clock. Up and down
contain identical RGB frames and exactly the same projected samples in
reverse cyclic order, with common phase at onset. Omit one complete
cycle, score the next complete cycle. Original optics and author-V are
separate hypotheses. No authority for the provisional angular scale.

According to [Ammer et al.](https://www.nature.com/articles/s41593-023-01443-z)
c prefers upward and d downward. Compare PD and ND peak depolarization
at the actual release input of every right T4c/d and T5c/d ending on the
specified VS/LPi paths. Use the existing t5_ct1_local engineering criteria,
amplitude >= 0.0001 mV, (PD-ND)/(PD+ND) >= 0.05, and report the symmetric
reversed fraction and amplitudes as well. At VS 10112 require positive
mean for down and negative mean for up relative to the adapted rest to
declare correctly opposed signs. Separately check whether signs persist
throughout the entire cycle. No interpretation as training or behavior.

The first high-contrast trial exceeded the original subthreshold scope.
Keep the stimulus and all conductance parameters. The isolated continuation
now records the first prepared voltage above −45 mV and all threshold events
at LPi and VS. Apply the same −52 mV reset after graded delivery and
22-tick refractoriness as the point profile. An ineligible target misses
its kick while upstream release and receptors continue to advance.
These events receive no returning point input. Once a spike occurs, the
reduced assay omits any effect of its ordinary outputs. Report VS voltage
after reset separately from counts so a larger drive cannot be inferred
from the mean alone. The ordinary subthreshold replay still refuses
excursions outside its domain. No whole-CNS spike claim follows.
