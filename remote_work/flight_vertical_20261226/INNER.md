# Natural support for the recorded pitch in R7 and R8

A gap in the annotated outer photoreceptors rules out simply widening the
L1/L2 filter on the left. The independent assignment workbook for both
eyes offers a distinct, testable source. The question is whether pitch
is distinguishable in the incident light at these **real** bodies.
No R1–6 cell, neural sign, gain or contact is reconstructed.

Use all R7 and R8 columns from the pinned
[MaleCNS supplement](https://github.com/flyconnectome/2025malecns/tree/67767d2233657983993ff6c2be48e836a935863c/supplemental_data).
Bind by exact side and both hex coordinates to the same [eye rays](RAYS.md).
Group by anatomical role as well as body type. No substitution for missing
rays. Use all six [recorded poses](GAZE.md), the same camera center and all
three pitch films. The original and the neutral control are repeated
configurations, not animals. The readout is the last recorded exposure,
after the imposed motion. The entire trajectories are preserved.

For a light receptor seeing any fixed nonzero nonnegative linear combination
of the three renderer primaries, a strictly brighter signal in *every*
primary ensures a strictly larger catch. This includes unknown but fixed
relative sensitivities. For each body and primary compare the lower bound
of the minimum across all head poses in one condition to the upper bound
of the maximum in the other. Enclose the FP64 bilinear products and sums
by outward rounding. The same rule applies to the original pose by itself.

* **Separated** requires one direction of pitch strictly brighter than its
  opposite in all primaries for all pairs of poses.
* **Ordered** additionally requires strict separation from the neutral
  signal in the same order. Count both polarities. This condition suffices
  for separation before transduction. An inconclusive interval or change
  in sign does not prove absence of information.
* Trace every eligible R8y through the previously nominated
  [Mi15 → MeTu3c → TuBu09/10 → ER2_b/c path](../../simplified_flight/r8_er2_structural.py),
  with each edge checked for actual presence in the original CSR and each
  destination its typed body. Count unique participants and actual contacts.
  Report the earlier two R8 bodies separately. Do not select an individual
  input by pitch response. An anatomical chain cannot determine a signed
  response or routing to leg motor neurons.

The output is a light-field diagnostic, not an alternative controller.
A receptor with no sensitivity to a simulated primary set (for instance
a UV receptor on an RGB display) has no such guarantee. Measured spectral
radiance, adaptation, noise, receptor potential, postsynaptic chemistry
and transmission are further questions. Copies of projected data retain
the [CC BY-SA 4.0 notice](../../THIRD_PARTY.md).
