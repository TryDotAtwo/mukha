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
