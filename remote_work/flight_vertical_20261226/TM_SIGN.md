# Temporal constraint before fitting T5

The projected direction test failed under both eye conventions. Determine
whether changing the rate scales of the current Tm relay can even reproduce
the temporal sign of the dark-flash response. The independent observations
are Kohn & Portes et al. [Fig. 3A](https://doi.org/10.1016/j.cub.2021.09.061).
Use the existing unsealed saline arms (20, 40, 160 ms), measured from the
first author sample. The 80 ms transfer exercise is separate. Tm1 and Tm9
are the primary sources. Include Tm2 and Tm4 only if the same pinned commit
supplies the verified fields. Use recording means and report the sign per
stored trace, without inferring the number of independent animals.

## Prediction before reading new summaries

In this restricted feedforward circuit the two low-pass updates have
nonnegative kernels. Darkening from gray makes receptor drive nonpositive.
R voltage cannot increase above rest. Release, arrival and conductance on
Ort remain at or below baseline, including during recovery from dark.
For one layer, define u as the target deviation from its rest, a as membrane
decay, s = exp(−dt g), s0 at rest, and E as the reversal of its inputs.
After the tonic subtraction used in the code,

    u_next = a s u + (E − rest) (s0 − s).

At L2/L3, E is below rest and s ≥ s0. The deviation stays nonnegative.
At Tm the excitatory reversal is above rest and s ≤ s0, so the deviation
also stays nonnegative by induction. The conclusion covers every nonnegative
strength, positive time constant and integer delay of these kernels, provided
the same-sign single owner per layer, resting initial state, no additional
currents and no spikes. The contrast cannot create an undershoot by adding
a pure delay. This is not a theorem about other CNS circuits.

Read the mean over the existing native_tm_flash_check 200–280 ms window and
the peak in [0,100) ms, using the same 0.2 ms source clock. Compare homologous
voltage deviations. A negative group late response beyond the 2e−10 mV
numerical tolerance contradicts the nonnegative prediction on the measured
mean. Report how many individual traces share it. These measurements do not
establish a synaptic mechanism or an uncertainty interval for a population.
If signs disagree, test a mechanism capable of changing sign rather than
adjusting a positive time constant for preferred motion.

## Phase-only counterfactual

A delay cannot account for the observed negative response. A separable
question is how much directional information the fixed graph could convey
if it had just the differential timing indicated by the four families.
Do not overwrite any simulated activity with an empirical waveform.

Use the existing native 20 ms flash means and the observed mean from each
family. This duration equals one camera exposure. Compute the phase of
the native response times the conjugate measured response over [0,400) ms
at the grating frequency (1 Hz), divided by angular frequency. These are
apparent shifts from a finite window. They are not absolute biological
delays. Subtract the earliest shift, round to 0.1 ms and apply the resulting
causal delays before the unchanged Tm → T5 release, including resting
history. Test the original temporal order with zero extra delay and reverse
the differential order via max(D) − D. Report sensitivity to the other
two available flash durations separately. Keep the original eye.
Use the identical second-cycle peaks, cell set and direction criteria
as the earlier matched-frame experiment. Check the split implementation
against its stored unshifted T5 peaks within 2e−10 mV. A useful relative
timing effect should increase the excess of preferred over reversed cells
in both channels versus zero and reversed timing. A result specific to
one calibration duration is insufficient for transport. This can justify
a mechanistic test. It cannot replace the Tm pathway in the flight runtime.
