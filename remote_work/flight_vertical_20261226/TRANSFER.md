# What can an external type label say about the first disputed currents?

The [first pulse differences](PULSE.md) identify lLN2F_a as a source
class whose effect should be checked. The experimental driver for the
Full cells in [Barth-Maron et al.](https://pubmed.ncbi.nlm.nih.gov/37967554/)
addresses LN2F_b. The [transmitter staining in Fig. 2](https://doi.org/10.1152/jn.00571.2025)
is also for the b subtype. The two labels are distinct.
The [female FlyWire type page](https://reiserlab.org/celltype-explorer-drosophila-female-adult-fly-brain/types/lLN2F_a.html)
shows GABA with only 36.5% displayed confidence. A pooled label can hide
disagreement. Inspect the individual rows before deciding whether to
transport a sign.

Use every exact MaleCNS flywireType ↔ FlyWire cell_type match from the
[pinned author table](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files).
The [column guide](https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/README.md)
defines top_nt as a classifier estimate. Do not weight by classifier
confidence or select a cutoff from neural activity.

Use an external chemical identity as a conditional proposal only if
all its rows predict the same named transmitter, the male consensus
is unclear, and any specific male marker and individual prediction
are compatible. Report the number of matching or discordant consensus
calls at known cells and types. These are two connectomes and potentially
related classifiers, with multiple cells per type. Concordance cannot
validate a receptor or provide independent animal replication. Report
how many of the previous ambiguous spikers and first differing sources
are covered. Leave every unresolved sign explicit. No simulated events
or foreground task performance enter the assignment.


## Measured crosswalk and conditional input

[Source](../../simplified_flight/thermal_type_evidence.py) · [run](https://github.com/TryDotAtwo/mukha/actions/runs/51993973131)

There are 139,248 individual rows in the external table. Where a
unanimous type prediction can be compared with known male calls, 60,267
of 63,559 cells agree and 6,347 of 6,505 types have no discordant
male consensus. Of the 3,142 unclear male labels there are 400 conditional
proposals, 834 mixed or unknown types, 1,544 absent mappings, 138 conflicts
and 226 without exact matches. Of the 58 previously active ambiguous
cells, 36 have proposals. All four female lLN2F_a rows predict GABA
with top scores of just 0.3305–0.3577. Both 10456 and 10096 qualify.
The low individual scores and conflicting calls at other types warrant
explicit uncertainty.

### Test before examining longer responses

Apply all 400 conditional proposals to the historical signed point
profile. Compare both uniform assignments of the remaining unclear
sources. These scenarios do not bound every mixed assignment.
Use the original quiet 70 ms parent and both bilateral heating and
sham at the original temperatures. At the end of the first 20 ms
fork each state including pending events. Continue the applied drive
in one fork and remove *all* external kicks in the other. Observe until
one isolated interspike interval of the slowest ambient channel after
the switch from the common parent. This is long enough to see each
source's isolated baseline period, with no assumption of stationarity.
Compare both PPL101, the complete right tibial panel and the recorded
candidate chain. Activity in the withdrawn arm measures persistence
under the equations, including any pending arrivals. It cannot establish
memory. No visual stimulus, induction, imposed interneuron events or
mechanical controller. Check the compiled backend at the archived
active 20 ms window against sparse events and monitored state before
using it. The full anatomical input here has point kinetics throughout.
