# LC10a and the visual input to a steering neuron

[Archived poses](https://github.com/TryDotAtwo/mukha/releases/tag/visual-sustained-20261229) ·
[Audit](../../simplified_flight/lc10_entry.py)

[Collie et al.](https://doi.org/10.1016/j.neuron.2026.01.001) identify two
inputs to DNa02 from LC10a via AOTU019 and AOTU025 in visual object
pursuit. The published receptive fields, behavioural state and stimulus
do not match the pitch scene. The narrow question here is whether
the corresponding path even transmits on that scene, and what could
admit a first LC10a event.

The [full graph](DNA02_INPUTS.md) includes both spike and graded
delivery. For cells receiving only point inputs we use the archived
events in the stored CSR order and compare the entire output train.
For mixed targets we retain the graded pair count and bound their
effect independently of release history. Substituting an empty spike
train for a graded input would drop a real path. Per-cell point-only
columns explicitly omit it.

Let u bound voltage relative to rest from above with u ≥ 0. Before
the first spike propagate positive point arrivals only. On each tick
the pre-threshold bound is A u + C g. The subsequent joint graded update
for a fixed conductance is increasing in this voltage. Its slope is
exp(−dt ΣG). At nonnegative relative voltage each positive reversal E
contributes at most dt Gmax (E−REST) relative to the pre-step bound,
using 1−exp(−x) ≤ x. For negative reversals use dt Gmax (REST−E)
as the maximum positive contribution of tonic subtraction.
Here Gmax is the maximum rate per contact times the published count.
Sum these terms and carry them into the next tick. This argument
permits every graded channel to be maximally favorable on every step.
It needs no voltage offsets from the recorded Mi1/Tm3 source cells.
An upper bound above the threshold is inconclusive.

## Direct entry

In [these records](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/efa9e2622c813f7e3728375a14511979d523dd82/flight/lc10-entry-20261229)
all 275 LC10a cells were silent at both pitches. The 14,210 contacts
to AOTU019 and 7,031 to AOTU025 therefore carried no LC10a spikes.
At fixed other histories removing the entire LC10 family preserves
all AOTU019 and AOTU025 events. Removing all visual projection inputs
changes 51 and 42 AOTU019 events at −12° and +12° despite a change
from 28 to 29 and 25 to 27 total spikes. Timing matters here.
There is no AOTU025 event at either angle.

At each angle 154 LC10a cells receive excitatory point arrivals.
Isolated from graded delivery, the maximum depolarization with
only positive arrivals is 0.750 and 0.622 mV respectively. But 255
cells also receive Mi1 or Tm3 graded input through 1,288 pairs and
3,893 contacts. Even the upper bound with arbitrarily favorable
graded release excludes a first spike for only 142 and 143 cells.

## Decision before reconstructing release

Instead of starting a new closed-loop episode, [replay](../../simplified_flight/lc10_graded.py)
the graded ancestors of these targets from the recorded retinal
voltages, measured source offsets used in the run and the complete
outer point event history. Check the predicted spike trains and
each available voltage witness in the reconstruction against the
archive. Preserve graded and point delays, pre-reset threshold test
and conductance order. Diagnose loss of excitation separately from
point inhibition by retaining only positive point arrivals at LC10a,
then omitting the point arrivals altogether. The latter measures
graded drive alone, including tonic subtraction.

Only conclusions to the first possible LC10a spike can be extended to
a feedback system. If no cell reaches threshold with all negative
point inputs dropped, further attenuation of those same inputs
cannot unlock this route. Each update to the pre-threshold voltage
is increasing in its prior voltage and point current. No LC10a
cell has a graded output here, so the rest of the system sees no
change before that first spike. If the bound is breached, the
recorded history no longer proves anything about later feedback.

## Result on the two recorded trajectories

[Per-cell results](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/edfcff92c06f1bde0823192171adfad452e30302/flight/lc10-graded-20261229) ·
[Implementation at the experiment revision](https://github.com/TryDotAtwo/mukha/blob/d5b7133cef3a98f9b53ab4f0ee70b6bef8a1f986/simplified_flight/lc10_graded.py)

All 6,106 retained internal cells had the correct empty spike history.
An empty raster is a weak check. The continuous voltage of Pm4 body
19437, selected from the available monitors by contact count, also
matched for 3,500/3,500 ticks per pose. The 275 LC10a voltage histories
are reconstructed. No LC10a voltage channel was independently archived.

| Maximum depolarization at the threshold test | −12° | +12° |
|---|---:|---:|
| Original input | 0.679 mV | 0.642 mV |
| All negative point input removed at LC10a | 1.613 mV | 1.480 mV |
| Graded input only at LC10a | 1.613 mV | 1.480 mV |
| Threshold above rest | 7 mV | 7 mV |

Both alternatives have the same maximum at body 25088. This does
not equate their other responses. Since every upper trajectory
remains below threshold, **any attenuation of the direct inhibitory
point arrivals into LC10a alone** preserves zero spikes in this
350 ms window at both poses. This result includes feedback under
unchanged starting state, other inputs and random draws. It does
not apply to interventions on graded ancestors or to longer trials.

The [male LC10a observations](https://doi.org/10.1038/s41586-024-08255-6)
use visual objects with specified angular sizes and speeds. Calcium
responses to these objects do not provide a cockpit voltage threshold.
Before changing transmission, separate contrast delivery and graded
release in a matched receptive field. No removal of inhibition or
change to the ordinary flight profile follows from this replay.

Run on the same worker with the bound graph directory, the existing
sustained ZIP under `optic` and the source table fetched by
`reference.t4_current_limit.get(5)`.

```sh
python -m simplified_flight.lc10_entry resources optic lc10_entry.json
python -m simplified_flight.lc10_graded resources optic lc10_graded.json
```
