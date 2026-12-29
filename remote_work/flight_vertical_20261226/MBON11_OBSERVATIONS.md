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

## Measurements and boundaries

The [reader](../../simplified_flight/mbon11_observations.py) generated the
[aggregate table](../../reports/mbon11_observations.json) from both author
workbooks. The latency values have been relabelled in inferred seconds,
without changing the source numbers. They lie on the 0.1 ms recording
grid after multiplication by 1000, e.g. 0.031 corresponds to 31 ms.
The [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC13624267.1/41467_2026_76608_MOESM1_ESM.pdf#page=15)
uses a millisecond axis. Latencies below a single sample if interpreted
literally as milliseconds would be incompatible with that acquisition.

### MBON11 excitability

Five males, 14 currents from 40 to 105 pA. All 14 **current means**
changed in the same direction for each measure. They are repeated
observations on the same flies.

| Observable | Pre | Post | Difference | Paired SEM range | Flies in mean direction |
|---|---:|---:|---:|---:|---:|
| Rate, Hz | 38.33 | 31.48 | −6.86 | 2.51 to 8.75 | 2 to 4 |
| First spike, ms | 23.92 | 32.28 | +8.36 | 1.17 to 5.91 | 3 to 5 |
| AHP voltage, mV | −36.37 | −39.20 | −2.83 | 0.68 to 2.65 | 3 to 5 |

A negative AHP voltage difference means a more negative trough.
A process enabled only **after** the first evoked spike cannot explain
the first-spike delay if the preceding state and input are fixed.
An altered initial state, tonic current, threshold or recurrent input
remain possible. Local puff exposure (500 ms at 10 mM in the pipette)
does not specify the concentration near a receptor. Step order and
elapsed time are coupled. The example after 83 s and a supplementary
example after 221 s cannot supply a common time constant. The saline
comparison concerns acute voltage. A matched sham for the whole
current series and an isolated KC input would distinguish additional
mechanisms. No postsynaptic gain is fitted here.

### Counterbalanced conditioning

Female flies, one hemisphere per fly, 2 Hz optical sampling with a
10 s baseline. After training or mock exposure, the second presentations
supply the optical readout. [Supplementary Fig. 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC13870268.1/41467_2026_79886_MOESM1_ESM.pdf#page=3)
specifies a 20–30 min interval. The two studies differ in sex, stimulus
and observable.

| Assigned reinforced odour | Control, trained minus mock | KC rab3 knockdown, trained minus mock | Interaction |
|---|---:|---:|---:|
| MCH, literal | +4.669 | +0.648 | +4.021 |
| OCT, literal | −6.025 | +1.646 | −7.670 |
| Both, literal | −0.678 | +1.147 | −1.825 |
| OCT, figure order only | +2.010 | −0.025 | +2.036 |
| Both, figure order only | +3.339 | +0.311 | +3.028 |

**Unresolved labels.** The literal primary analysis fails the two-sign
criterion. In Fig. 1h the [workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC13870268.1/41467_2026_79886_MOESM3_ESM.xlsx)
calls columns B,D OCT and C,E MCH. The
[figure](https://pmc-oa-opendata.s3.amazonaws.com/PMC13870268.1/PMC13870268.1.pdf#page=3)
prints MCH on the left and OCT on the right in both groups. The
[geometric check](../../simplified_flight/mbon11_panel_match.py) assigns
one table row to one printed line, minimizing the largest vertical error
over **both** endpoints. It does not use signs or the claimed conclusion.
All 23 pairs fit the same left-to-right numerical order, within 0.205
PDF points, smaller than the plotted point radius of 1.152. Respecting
the workbook odour labels on the plot would require at least 14.140
points in controls and 8.272 in knockdown. The 19 pairs of Fig. 1g
agree with their labels, within 0.427 points.

The [sensitivity result](../../reports/mbon11_panel_match.json) uses
figure order for the trained groups only and leaves both mock groups
unchanged. Omitting any one fly preserves the sign of its combined
interaction, as it also does for the opposite literal result. This
does not tell us which odour was physically delivered. Get the per-fly
stimulus log or an author-confirmed assignment before using the OCT
contrast for validation. No fit, no change to the contact profile and
no acceptance of pitch learning.

To reproduce on a remote host with openpyxl and PyMuPDF run

```sh
python simplified_flight/mbon11_observations.py
python simplified_flight/mbon11_panel_match.py
```

Both commands can take an existing folder of the original files as
their sole argument. See the [source protocol](https://github.com/TryDotAtwo/mukha/blob/2570f0e3ae5ce8ae7cc16b7bd4f4230051b0205f/remote_work/flight_vertical_20261226/MBON11_OBSERVATIONS.md).
