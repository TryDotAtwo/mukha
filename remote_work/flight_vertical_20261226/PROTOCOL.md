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
