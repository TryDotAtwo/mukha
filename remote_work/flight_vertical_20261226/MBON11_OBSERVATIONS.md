# Measurable consequences at MBON11

Decision before reading response values in the source tables. Published directions,
group sizes, definitions and table layouts are already known. This is an external
model check, not a blinded discovery or a fit. No new closed-loop run is justified
to test an output the local equations cannot express.

* [Dopamine puff](https://doi.org/10.1038/s41467-026-76608-y),
  Fig. 7l and Supplementary Fig. 8i,j. Use all common steps tabulated
  before and after the puff. Compare the mean post minus pre over the current
  grid and show each step. A fly is one observation. Rows lack explicit animal
  IDs, so the mean must be pairing invariant. Bound the number of concordant
  fly differences and the paired SEM over all row matchings. Do not estimate
  kinetics from the step order. The 40 pA example has a specific elapsed time
  that cannot label the whole series.
* [Rab3 perturbation](https://doi.org/10.1038/s41467-026-79886-8),
  Fig. 1g,h and Supplementary Fig. 2a,b. Use the paired difference in peak
  GCaMP6m response per fly, unreinforced minus reinforced identity, with the
  assigned identity retained for mock training. Decode by headers, since S2b
  reverses columns. Within each genotype subtract the corresponding mock mean
  for each reinforced identity. Average the two assignments with equal weight
  to cancel a fixed additive odour bias. Report the control minus knockdown
  interaction by assignment and overall. Give within-group SEM and sensitivity
  to omission of one fly, not a made-up independent sample count for pulses.
  Positive corrected control contrasts for **both** assignments distinguish an
  odour-contingent response from an identity-only or equal additive shift.
  A positive interaction indicates attenuation in the knockdown. No arbitrary
  significance cut or inferred synaptic scale is needed for these descriptive
  tests.

For the isolated structural prediction fix the starting voltage, refractory
state, ordinary conductances, imposed current and incoming activity. Suppress
KC release throughout the clamp. The [artificial profile](../../simplified_flight/live_gamma1.py)
acts only on delayed KC contributions. A DA perturbation confined to that
profile then gives zero change in direct excitability, by induction on the
ticks. A nonzero observed difference calls for an additional mechanism **or**
a change in recorded initial or network conditions. No claim of a synaptic
block in vivo, no direct conversion from a puff to PPL101 spikes and no
equivalence of somatic excitability to a memory specific to one stimulus.

A nonzero gain at 10 s must separately satisfy the [release bound](LOCAL_EXPRESSION.md).
The imaging result is an optical target at a later time. It cannot assign the
gain of an individual anatomical contact. Keep presynaptic release, the
MBON11 membrane and the calcium observer distinct.
