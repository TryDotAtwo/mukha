# Measured soma and graded release are distinct operating points

The [causal isolation](RELAY_CAUSAL.md) leaves the recurrent return onto L1 as a leading source of growth. The original sigmoid has its maximal derivative at the imposed resting potential of −52 mV for all three classes. [Groschner et al., Fig. 3a](https://pmc.ncbi.nlm.nih.gov/articles/PMC8891015/) provides aligned presynaptic voltage signals, including Mi1 and Tm3. Its [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC8891015.1/41586_2022_4428_MOESM5_ESM.xlsx) contains a shared 10 ms grid with 800 points. The authors applied junction-potential correction and aligned the recordings by voltage templates and receptive field location. The recorded soma does not specify the terminal offset or a half-release voltage in these cells. The source does not give a stimulus-onset marker for every sample or a mapping onto MaleCNS body IDs.

**Diagnostic choice.** Use both first and last supplied columns in time for each of ON and OFF as snapshots, without selecting a convenient window. Only the first-sample means were seen in the inventory. Treat these as operating-point hypotheses. The source does not establish that the first sample of the ON condition has reached a stationary state in darkness. Use all available traces within each class, keep the two cohorts separate and compare (i) applying the sigmoid to the population-mean voltage and (ii) averaging individual release and derivative values. The second represents equal contributions from recorded cells under a common voltage perturbation. It is not a mapping of individual synapses. All calculations leave the numerical parameters of the original release law fixed. No search of offsets, gains, kinetics or anatomical assignments.

Let S be the existing sigmoid with midpoint −52 mV and width r. Its derivative is a/(4r), where a=4S(1−S). This factor is between zero and one. First isolate derivative attenuation with tonic level fixed. Then recompute the shunt, driving force and derivative jointly using S and a. In the second case the code retains a fixed point through the same subtraction of the predicted tonic term. This explicit assumption can conceal compensating membrane currents and must be separated from an observed physiological balance. Vary only the Mi1/Tm3 output law. The L1 release point and all other operators stay unchanged.

Use the nonnegative comparison matrix K from [the linear calculation](EQUILIBRIUM.md). Separate L1 and the other cells M. Verify K_LL=0. An unstable or marginal mode implies componentwise inequalities |u_L|≤K_LM |u_M| and |u_M|≤K_MM |u_M|+K_ML |u_L|. Eliminating L gives

    |u_M| ≤ P |u_M|,   P = K_MM + K_ML K_LM.

For a positive w, the maximum entrywise ratio (Pw)/w below one excludes such modes. A ratio exceeding one does not diagnose an instability in a signed circuit. Compute the two-sided Collatz bounds on ρ(P) using the computed eigenvector only as a witness. With fixed tonic levels and uniform Mi1/Tm3 relative slope a, P becomes aP. Thus 1/ρ(P) gives a boundary for this sufficient test, and a common absolute displacement exceeding 2r arcosh(1/√a) is sufficient when both classes have at most this slope. A matrix-specific check at each landmark also allows different factors. Classify as unresolved whenever this test cannot decide. Across all 800 samples report the count meeting the conservative common bound, without claiming that pointwise stability establishes stability of a varying system.

The difference between a predicted stable operating point and a measured stable neuron is consequential. Even a certificate on both sides does not determine how to move the operating point, prove validity throughout the data or justify replacing the ordinary profile.

## Linear result

[Measured comparison ratios](https://github.com/TryDotAtwo/mukha/actions/runs/52134051225/job/161207410014). For the original shunt, the two upper ratios are 8.54075 and 8.22927. A shared relative slope strictly below 0.1170857 is sufficient. On the present sigmoid, with a single voltage per class, a common magnitude of displacement greater than 6.940 mV suffices. Neither quantity is a biological cutoff. For a distribution the mean slope must be computed directly. The component-specific calculation is less conservative.

| ON first sample | Mi1 relative slope | Tm3 relative slope | Sufficient upper ratios, old tonic | Sufficient upper ratios, updated tonic |
|---|---:|---:|---|---|
| Sigmoid applied to mean | 0.00343 | 0.00927 | 0.05044 / 0.04833 | 0.06863 / 0.06629 |
| Average across individual sigmoid responses | 0.04256 | 0.13872 | 0.71225 / 0.68114 | 0.95752 / 0.92198 |

The last OFF sample also satisfies the two component tests. The opposite endpoints are unresolved by these positive majorants. A highly localized eigenvector can give a very loose upper ratio over small coordinates. Do not interpret such values as estimates of physical gain. Of 800 ON samples, the simple common bound at fixed tonic holds for 384 using the first averaging order and just 4 using the second. The OFF counts are 397 and 392. Passing this condition does not require every cell to have the class-averaged derivative in the animal. The numerical model here assigns that derivative to every cell in the class.

## Finite check on the same inputs

Keep the old profile as the default. Add one explicit conditional release option to the current full graph with fixed voltage offsets for each transmitter cohort. Use the first sample of the ON recording, the operating point that motivated the question. Give each measured trace equal weight. Apply the cohort average after the sigmoid at every live source voltage, retaining source identity, tonic level, target order, delayed history and original kinetics. This is the more demanding of the two ON-first comparisons and retains the measured dispersion. The source values specify only a distribution at initialization. Neither subsequent frames of the experimental voltage trace nor target voltages are injected. Do not select between variants after observing the result.

Repeat the archived dark trajectory and fork the same weak pulse and no-light control from one active checkpoint. Record any mismatch in light, channels, L2 voltage, return conductance or receptor voltage. Compare the recurrent voltage norms, spikes and the range of paired voltage differences over all cells per readout, indexed from zero at the fork. In particular, a reduction of spontaneous amplification accompanied by loss of downstream drive is insufficient for a flight demonstration. Firing anywhere in darkness is not itself a failure. The only new claim is about the conditional release law on the finite test.

## Finite result

[Full signed CPU job](https://github.com/TryDotAtwo/mukha/actions/runs/52134655222/job/161209290536) · [live run](../../simplified_flight/relay_live.py) · [optional law](../../simplified_flight/lamina_ort.py). With `relay_offsets_mv` the 3,827 Mi1 and Tm3 bodies each see their own simulated voltage displacement at a discrete distribution of release offsets. There is no tuning to this graph or reassignment of contacts. The profile represents a population average at each source. It does not resolve cell-specific release properties. The electrode-to-terminal mapping remains unmeasured.

Both local comparison ratios remain below unity. The 500 ms dark history now gives zero point emissions and peak norm 0.15574 mV in the active component, versus 13 emissions and 18.82777 mV at the old midpoint. The other side remains at rest. Asynchronous molecular activation continues, so monotone decrease during the ongoing dark input is not implied. All receptor and L2 fields compared to the archive, including photon counts, match.

During the 42.3 ms following the split, the pulse and sham each give zero spikes. Extrema below are over all bodies of each label and times in the observation, with the post-tick voltage in the light branch minus its counterpart in the dark branch. Initial differences are at floating-point resolution.

| Readout | First relative tick | Max absolute ΔV, mV |
|---|---:|---:|
| L1 | 76 | 0.302825 |
| L2 | 76 | 0.327474 |
| Mi1 | 95 | 0.193942 |
| Tm3 | 95 | 0.072025 |
| T4 | 124 | 0.001570 |
| T5 | 128 | 0.000055 |
| VS | 175 | 0.000000244 |
| Decoded motors, monitored PPL and descending readouts | none | 0 |

This establishes a finite graded response in the implementation. The reduction in spontaneous amplification could conceal loss of useful output and is not grounds to make this the production profile. The [first-spike bound](RELAY_ENVELOPE.md) asks about changing illumination without changing the model.
