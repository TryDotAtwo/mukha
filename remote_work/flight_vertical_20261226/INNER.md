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


## Result on incident light

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/51987347981) · [Body-group counts](inner_observations.json)

| Role | Mapped | Separated in original pose | Ordered in original pose | Separated across poses | Ordered across poses |
| --- | ---: | ---: | ---: | ---: | ---: |
| L R7 | 608 | 31 | 2 | 8 | 0 |
| L R8 | 625 | 39 | 6 | 11 | 0 |
| R R7 | 680 | 42 | 9 | 14 | 0 |
| R R8 | 693 | 51 | 12 | 19 | 0 |

Of 2,628 author-assigned bodies, 2,606 map to known rays. Among R8y,
204 left and 235 right have a complete path through the named classes.
Exactly one on each side also satisfies the two-direction light criterion
across all poses. The two previously selected right-side bodies 231360
and 192346 satisfy neither criterion even at the original pose in this
stock cockpit. This is a different scene and registration from their
original two-column side-panel measurement.

## Graded transmission hypothesis

Apply the existing R8 panel and Mi15 replay parameters unchanged to
**all** R8y → Mi15 → MeTu3c pairs on the graph. Reuse the saved 18 films.
The original neutral eye provides one frozen zero for all head poses.
The conditional source voltage uses the earlier average of linear RGB
and panel conversion of 0.10 mV/tick. Both stages use the original
positive conductance hypothesis, including baseline compensation. See
[earlier assay](../../simplified_flight/resident_r8_panel_check.py),
[second stage](../../simplified_flight/mi15_metu_replay.py) and
[Davis et al.](https://doi.org/10.7554/eLife.50901). Transmitter markers
do not measure the sign or gain of a specific connection. Unmapped
sources remain at baseline in the replay. The envelope separately lets
every R8y release maximally, including those without a camera ray.

A conditional first spike past Mi15 would warrant testing a point link
to the next layer. If the upper bound excludes a spike, characterize
the graded response first. Report the same terminal-pose criteria on
voltage with the existing numerical tolerance per operand, any spike
during the movie, and the upper bound for every recipient at every time.

For each target sum the real contacts times the presynaptic release
ceilings. Let this be M and let the total contact count be N. With
h(x) = 1 − exp(−dt·rate·x), c = exp(−dt/τm) and D the difference between
reversal and rest, the invariant rise is

    B = D [ h(M) − h(N/2) ] / [ 1 − c (1 − h(M)) ].

This follows by maximizing the compensated step at the upper limit of
its incoming conductance. Steps are monotone in voltage and the upper
limit is below reversal. A reset cannot increase this nonnegative upper
bound. The two filters and the delay preserve their source caps. At
the second stage bound the presynaptic samples by cB since both stages
read before either writes. The absolute second-stage ceiling for any
common positive rate follows from concavity of h and a denominator ≥ h(M).
It is D [1 − N/(2M)] with stage one fixed. This says nothing about
arbitrary additional inputs or other receptor laws.

## Signals along the two physical edge sets

[Run 51988214865](https://github.com/TryDotAtwo/mukha/actions/runs/51988214865) · [Code](../../simplified_flight/inner_chain.py) · [Numbers](inner_chain_observations.json) · [Movie and trace archive](https://github.com/TryDotAtwo/mukha/releases/tag/inner-vision-20261226)

| Population | Cells | Peak rise mV | Maximum under any input mV | Two directions separated | Also ordered against neutral | Model spikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R8y | 481 | 7.0424 | — | 10 | 1 | 36 in four cells |
| Mi15 | 674 | 1.3012 | 2.2828 | 11 | 1 | 0 |
| MeTu3c | 165 | 0.7961 | 3.6925 | 7 | 0 | 0 |

The two stages used 858 pairs (10,706 contacts) and 3,806 pairs
(34,063 contacts). Counts pool the graph, with one effective observation
per body across 18 movies. The voltage experiment used one assigned RGB
average and input history. Its ordering need not hold for different
spectral sensitivities. The R8y events arise from the artificial point
threshold. They do not establish spiking by biological photoreceptors.

Even full release cannot bridge a 7 mV gap at the two relays in this
isolated positive-conductance model. The weaker test allowing arbitrary
second-stage gain still excludes 51 of 165 targets. The other 114 are
unresolved by that test, with a maximum ceiling of 11.52 mV. This is no
evidence of spiking and gives no justification for raising that gain.
Input from other receptors, receptor identity, graded transfer through the
remaining stages, actual light and voltage sensitivity, and feedback
remain outside this result. The next whole-graph question is whether a
different edge carrying the R8y events can bypass these silent stages.

[Remote readback](https://github.com/TryDotAtwo/mukha/actions/runs/51989222495)
verified all 4,160,277 bytes of the inner-vision archive. SHA-256
`a1a9bcead9ba609fed51a323937434252980337d1266ff487a020499a265181c`. The replay reads this archive directly on the worker.
