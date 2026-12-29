# Internal heat sensing and what the heater can identify

The AC intervention in [Alpert et al.](https://galliolab.neurobiology.northwestern.edu/pdf/Cub2022.pdf#page=4)
separates a sustained response from antennal onset. Compare stable LPN firing
at 28 and 30 °C to 25 °C within each plotted series. Subtract the rise in
the AC-Kir2.1 group from that in controls. Use the printed mean lines and
the plotted tick marks, allowing each centre to move over its own stroke.
A nonzero contrast challenges an AC-independent model of the drawn means.
The observation and the current zero weight for serotonin were already
seen. This is a descriptive check of a proposed mechanism. It does not
estimate sampling uncertainty or the efficacy of a specific receptor.

The adult molecular flight command receives an arista temperature. It lacks
a measurement of brain temperature under the same exposure. Compare the
actual temperature targets with the AC set identified by both aDT4 and the
AC neuron annotation. Preserve all direct and two-edge connections from
these cells to PPL101 and all direct inputs to LPN. No anatomical path
constitutes a calibrated transmitter, sensory latency or reinforcement.

## Which serotonin receptors have independent transcript support?

Before inspecting expression, use [GSE157504](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157504)
and the [authors' retained clock cells](https://github.com/rosbashlab/scRNA_seq_clock_neurons/blob/c8641b1354bd8c663c085cf05406050d6a6c2115/clock_neurons_annotation.csv).
The study used pooled material. There are 52 retained LPN cell records.
Keep all five 5-HT receptors. Report detection of at least one UMI,
total UMIs and the number of detected cells for each of the four
author-defined repeat groups. Show all other retained clock cells as
a comparison for technical detection. No imputation, cluster redefinition,
selection of a receptor by desired sign, or conversion of counts to current.
Retain the distinction between a recorded zero and a missing gene.
These data may identify candidate targets for an intervention. The LPN
cluster alone cannot resolve LPN_a vs LPN_b, individual animal effects,
localization, co-transmission or effective kinetics.

## What can a change in AC firing do here?

[Graph and operating point](../../simplified_flight/internal_heat.py) ·
[Readout in the molecular session](../../simplified_flight/molecular_session.py) ·
[Fig. 1E and 2H digitizer](../../simplified_flight/thermometer_reference.py) ·
[Clock cell counts](../../simplified_flight/lpn_5ht_expression.py)

The published graph has four aDT4 cells, exactly the four entries carrying
the FlyWire label AC neuron. There are two per side as in
[Alpert et al., Fig. 2 and methods](https://galliolab.neurobiology.northwestern.edu/pdf/Cub2022.pdf#page=4).
The pair of labels comes from the same metadata. It does not establish
one-to-one matching across specimens. All four have consensus serotonin,
also consistent with [independent immunostaining](https://pubmed.ncbi.nlm.nih.gov/21510718/).

| LPN body | class | 20049 R | 70764 L | 153891 L | 218843 R | contacts |
|---|---|---:|---:|---:|---:|---:|
| 14711 | a | 20 | 17 | 7 | 19 | 63 |
| 15634 | b | 3 | 2 | 0 | 0 | 5 |
| 17620 | a | 15 | 9 | 6 | 19 | 49 |
| 18668 | a | 15 | 7 | 9 | 5 | 36 |
| 512906 | b | 1 | 6 | 0 | 4 | 11 |
| 524719 | a | 22 | 16 | 20 | 31 | 89 |

All 21 pairs and 253 contacts are present. There is no direct AC input
to either PPL101. Nine different intermediate cells link ACs to 11327
and 26 link them to 11900. Path counts alone carry no sign or latency.

Two omissions have distinct consequences. Changing the commanded temperature
from 25 to 30 °C directly changes seven antennal VP2 inputs and **zero ACs**.
Indirect AC activity could still change. In the flight point profile
(`sham-no_current`), every spike of an AC contributes exactly zero to the
point current, for any spike history. [The point owner](../../simplified_flight/live_signed_point.py)
multiplies each count by its presynaptic unit, and that unit is zero.
A change to the thermometer alone cannot restore this link.
At the initial tick, the ordinary molecular setup with the artificial
γ1 profile, point APL and the lower muscle endpoint also had no AC
in any graded source, local presynaptic or teacher slot, receptor or
motor channel. The flight readout matched the separate anatomical
calculation. This was a load-time check without advancing the network.
The per-session `thermal_projection` block now exposes the endpoints and
the count of AC contacts carrying nonzero point current for the loaded
profile. It adds no input, timing rule or saved neural state.

### Independent numerical target

[Alpert et al., Fig. 2H](https://doi.org/10.1016/j.cub.2022.07.060)
shows stable firing in the regular preparation and with Kir2.1 in AC.
Both groups contain six recorded cells, from four and two animals
respectively. The red mean polylines give the following values in Hz.

| Temperature | Control | AC silenced | Excess rise from 25 °C | Reading range |
|---|---:|---:|---:|---:|
| 25 °C | 4.410 | 1.868 | baseline | — |
| 28 °C | 8.063 | 2.980 | 2.542 | 1.885 to 3.199 |
| 30 °C | 9.202 | 3.368 | 3.292 | 2.635 to 3.949 |

The range propagates the widths of the mean strokes and calibration ticks.
It excludes zero under this reading convention. It gives **no confidence
interval over animals**. There is a large pre-existing baseline difference.
The two genotypes, heating kinetics and other inputs cannot be identified
from the two curves. Under the counterfactual of changing only the AC
output, the point pathway predicts zero change in either rise. This
contradicts an attempt to explain the printed differences by the present
AC pathway. It does not identify a causal conductance from those means.
The figure's early burst is a separate observation. Fig. 1E in the archive
retains the individual vector markers that could be read for AC firing.
A digitized value near zero is −0.006 Hz due to the plot geometry.
It is retained as a reading, never used as a negative firing rate.
A steady temperature plot gives no transient spike times for a 5 ms pulse.

### Receptor candidates

All 2,615 annotated records matched one barcode each among 8,060
columns, keeping date token, collection, lighting condition, phase number,
plate and barcode. The DD phase token CT in GEO is written zt in the
annotation. Preserve the distinction from LD in every comparison.

| Receptor | DD 1 / 15 | DD 2 / 10 | LD 1 / 17 | LD 2 / 10 | LPN / 52 | Other clock / 2563 |
|---|---:|---:|---:|---:|---:|---:|
| 5-HT1A | 8 | 8 | 13 | 9 | 38 | 1996 |
| 5-HT1B | 7 | 4 | 3 | 4 | 18 | 990 |
| 5-HT2A | 1 | 0 | 2 | 4 | 7 | 666 |
| 5-HT2B | 3 | 4 | 5 | 2 | 14 | 974 |
| 5-HT7 | 2 | 1 | 8 | 3 | 14 | 360 |

All five transcripts have direct support in this cluster. Even the most
frequently detected receptor, 5-HT1A, also appears in a large fraction
of other clock records. [Ma et al.](https://elifesciences.org/articles/63056)
explicitly discuss possible under-recovery or misassignment of LPNs.
Retain uncertainty about individual receptor function. A useful discriminant
would be identified AC stimulation with an LPN recording, with and without
a selective receptor perturbation, measuring baseline and sustained responses
under matched antennal input. No current sign was changed.

### What does this imply about learning?

[Converging circuits, Fig. 3](https://www.sciencedirect.com/science/article/pii/S0960982214007799)
reports impaired odor-temperature conditioning after blocking AC output.
The comparison involved warmed tubes at 34 °C, a different protocol
from the brief 25–30 °C arista drive. The LPN response alone does not
locate the reinforcement path. [Tomchik, Fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3711641/#F3)
found no reliable MP1 response to a warm ramp at the head.
[Chiang et al.](https://www.sciencedirect.com/science/article/pii/S0960982226011140)
describe recruitment of PPL1-γ1pedc by heat and dependence on hydration.
The latter abstract does not resolve input latency or the separate AC
contribution. A physiological teacher still needs matched temperature
trajectories, separate AC/antennal manipulations and an identified PPL101
readout followed by a local dopamine observation. No arista phase or
heater threshold has been selected from these data.

### Reproduction

Use the pinned in-press PDF with PyMuPDF, the two files in `INPUTS`
of the clock script and the [staged graph](../../simplified_flight/retinal_vertical.py)
including its original graph.zip. From the repository root run

```sh
python -m simplified_flight.thermometer_reference Cub2022.pdf ac_reference.json
python -m simplified_flight.internal_heat resources ac_reference.json ac_paths.json
python -m simplified_flight.lpn_5ht_expression GSE157504_RAW.tar clock_neurons_annotation.csv lpn_expression.json
```

[Three derived records on HF](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/0f14c6c43795e7091f45d70b4e2b280505636c05/flight/internal-thermal-20261229)
