# Does local CT1 geometry distinguish upward from downward input?

The timing-only challenge failed to transfer. Test whether pooling the
whole CT1 discards a spatial offset. The motivation is the measured
[compartmentalization of CT1](https://www.sciencedirect.com/science/article/pii/S0960982219303987)
and [opposing Tm9 and CT1 input sites](https://www.nature.com/articles/s41467-021-24986-w).
This question concerns the current vertical endpoints of the flight path.

1. Require the CT1 10009 reconstruction and exact agreement of confidence
   filtered Tm1/Tm9 → CT1 and CT1 → selected T5 contacts with the MaleCNS
   CSR. Use closest SWC segments with their fractional cable positions.
   Report residuals. Never join disconnected trees by spatial proximity.
2. Compute weights from every retained afferent i to every efferent j
   proportional to exp(−SWC path length / λ). Use all three prior CT1
   hypotheses (2, 5, 10 µm). Normalize at each output, then sum outputs
   by target. Report disconnected outputs and the contact-mass balance.
   The control pools all Tm1 and Tm9 inputs, preserving CT1 output counts.
   These are hypotheses about local sensitivity. There is no claim that
   a single exponential equals a biophysical cable solution.
3. Before voltage simulation, test the following placement. For motion
   up in T5c and down in T5d, CT1 should draw from the leading side of the
   field and Tm9 from the trailing side, relative to the pooled direct
   Tm1/2/4 center. Compare signed offsets, their medians, and how often
   *both* inequalities hold for the same target. Use both optically mapped
   coordinates and, separately, assigned dorsal column coordinate hex1+hex2.
   Count missing support. Use contact-weighted centroids, with normalization
   per successive postsynaptic cell. A missing coordinate supplies no
   coordinate weight. It is not assigned a position at zero.
4. Compare local versus pooled counts and sign separately by subtype, λ
   and axis. A consistently improving observed geometry warrants a causal
   perturbation with rated inhibition and simultaneous competing currents.
   Do not infer receptor identity, a delay, the absolute release strength,
   voltage selectivity, a biological length constant or learning from this
   positional measurement.

## Causal test frozen after geometry

At λ=5 µm the assigned-column criterion holds in 681/698 T5c and
459/464 T5d. With the implemented optical support it holds in 388/509
and 290/359 on the original axis, 423/509 and 314/359 on author-V.
The corresponding pooled counts are 342/698 and 259/464, 199/509 and
177/359, 218/509 and 198/359. All three previous attenuation lengths
increase simultaneous placement in both subtypes and both projections.

Use the previously chosen focal condition of native_ct1_replay (5 µm,
20 ms, maximal inhibitory conductance 0.15 times leak at 22 contacts).
Hold the implied strength per contact fixed at other sites. Keep real
Tm1/Tm9 sources and both chemical delays. Allow additional Tm inputs
only through their own registered R1-6 and lamina contacts. Unrepresented
sources hold resting release. Compare removal of Rdl, tonic-only Rdl,
pooled versus spatially resolved inhibition and half-strength Rdl.
Here the effective CT1 state is a low-pass of the spatially resolved
deviation of Tm transmitter release, with a single intervening prepare
between the two delays. The two graded kicks see the same initial voltage
and subtract their respective tonic contributions. These changes apply
only to the isolated T5 assay. There is no intervention in actual flies.

Use both matched movies without the phase-only delays. Require the no-Rdl
peaks to match the original stored peaks. For each class and eye map
compare expected minus reversed counts at the existing thresholds. Report
the median signed index. Locality would support further testing if it
improves both counts and medians over pooling and tonic-only control
in both subtypes. A consistent sign without meeting the threshold is
evidence about the mechanism, not acceptance. Do not fit to this test.
