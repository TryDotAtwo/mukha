# Dark depolarization, fixed channel history, independently measured resistance

## Scope fixed before evaluation

Question. With the recorded high-flux TRP opening history fixed, can a tonic depolarization of the size seen under interruption of the first synaptic loop hide the excess response? This is a necessary-condition calculation. It never feeds a recording into flight. A voltage change can alter calcium and later openings in a fully coupled cell. This bound does not constrain that different history.

Use three distinct external comparisons. [Zheng et al. 2006, Fig. 6](https://rupress.org/jgp/article-pdf/127/5/495/1782854/495.pdf#page=8) describe 10–15 mV below WT for warmed shibire. [Dau et al. 2016, Discussion](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2016.00019/full) discuss 15–20 mV relative to the permissive temperature. Neither contrast directly measures a wild-type 20 °C tonic current. Apply the reported shifts to our isolated dark voltage only as conditional cases. [Li et al. 2019, Fig. 4C–D](https://eprints.whiterose.ac.uk/id/eprint/146925/7/Li%20et%20al%20%28JNS%20accepted%2031%20May%202019%29.pdf#page=43) report absolute WT mean −57.2 mV (SD 6.1), and input resistance 124.8 MΩ (SD 52.7, seven recordings). Evaluate this mean separately. There is no individual covariance in the figure summary. Do not equate group means to one cell or use the shifts as confidence limits.

For the membrane step write K for the sum of open potassium conductances, G for the recorded TRP conductance density and h for the 0.01 ms substep. For V in [−85,0], the three activation gates cannot exceed their steady values at zero if initialized at a dark equilibrium. This follows by monotonicity and the convex exponential updates. Bound inactivation gates by one. The resulting maximum K gives the smallest possible next voltage for each V, since V+85≥0. Drop nonnegative inward feedback. The resulting step is still increasing in V because 1 − h(Kmax + 0.006 + G)/4 ≥ 0 even at 25 channels per site. The lower comparison trajectory starts at −85 mV and remains above it. For the raw peak it suffices to proceed up to the first positive voltage. For the filtered bound require the full trajectory to stay at or below zero.

For every grid phase, filter the pointwise lower and upper envelopes with the signed weights of the same Bessel observation. Apply the lower voltage wherever the impulse weight is positive, the upper voltage otherwise. Include the dark baseline separately. The bound is numerical for the sampled model. If the lowest possible peak at the most depolarized endpoint exceeds 60 mV at every sampled phase, the entire corresponding interval of shifts is insufficient in this conditional family. Otherwise leave the interval unresolved. The 60 mV here is the top of Randall's typical selected-cell range only.

In parallel, for each proposed resting voltage, use the actual stationary K and chloride currents. Report the tonic current required at that voltage, instantaneous and stationary differential input resistances and the additional conductance needed to match the Li group resistance under a DC interpretation. Voltage and current alone give a continuum of pairs (conductance, reversal). If the two group means are interpreted as one DC operating point, solve the two equations for the required pair and compare to an explicitly hypothetical −5 mV reversal in the author WT example. The experimental step, neuronal feedback and gating kinetics may invalidate the DC assumption. These calculations are for discrimination, not a new graph profile.

## Results

[Calculation](https://github.com/TryDotAtwo/mukha/blob/f98703d94d25e1f081cef96435dee2c401c8bfe6/reference/dark_conductance.py) · [Run](https://github.com/TryDotAtwo/mukha/actions/runs/52123887839/job/161174806557)

The potassium ceiling is 5.55661 mS/cm². The minimum discrete multiplier on this channel history is 0.33029. Reconstructing the original Bessel output using the triangular basis differed by at most 5.69·10⁻¹⁴ mV. The raw lower envelope reaches −1.76379 mV.

| Conditional dark voltage | Lower bound on raw peak, mV from dark | Filtered lower bound across phases, mV |
|---|---:|---:|
| Isolated plus 15 mV | 65.229 | 65.213 |
| Isolated plus 20 mV | 60.229 | 60.213 |
| −57.2 mV | 55.436 | 55.421 |

At fixed openings and with the stated inward-current condition, even the most depolarized endpoint of each temperature-based comparison exceeds the upper selected-cell scale. The second margin (~0.21 mV) is too small to treat as a biological exclusion given the approximate source values. The Li mean permits a lower envelope below 60 mV. The [coupled check](LI_CHANNEL_TRANSFER.md) explicitly allows changing openings and a current reversal, outside this bound.

At −57.2 mV the dark steady membrane requires 85.5565 pA of depolarizing input. Its intrinsic instantaneous and DC slopes are 3.264 and 4.944 nS. The additional 1.639 nS at −5 mV gives 151.9 MΩ in the DC limit, or 204.0 MΩ with gates frozen. A current source at the same voltage gives 202.3 MΩ at DC. The original isolated resting equilibrium is close to −81.993 mV with a stationary resistance of 554.3 MΩ. The 124.8 MΩ group mean taken literally as a DC constraint would instead require an additional 3.069 nS with reversal −29.323 mV. That inversion is not a measurement of a specific synapse, and it does not license assigning this value to the graph.

[Данные и снимки](https://github.com/TryDotAtwo/mukha/releases/tag/molecular-ray-20261227) · [Графики](https://github.com/TryDotAtwo/mukha/releases/download/molecular-ray-20261227/visual.png)
