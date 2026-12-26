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
