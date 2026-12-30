# Which position and movement classes align across two reconstructions?

The [X-cluster traces](CLAW_TRANSFER.md) carry two polarities.
They do not identify the individual axons in MaleCNS. The optional
right knee path takes 913052 (SNpp51) to be extension-sensitive.
Before using an angle law, test the independent anatomical support for
that assignment. A new simulation with altered gain does not measure
this correspondence.

## Scope before comparing contact profiles

Use the [Lee et al. sensory annotations](https://github.com/sagrawal/Lee_2024/tree/4328b1d5549749f1014c4d73cccc0c5241d98ae4/synapse_tables)
on the left foreleg. The [paper](https://doi.org/10.1038/s41467-025-59302-3)
assigns functional classes by morphology and light microscopy.
The sensory axons are an incomplete sample from another specimen.
The [MANC discussion of Fig. 59](https://elifesciences.org/reviewed-preprints/97766#fig59)
predicts effects on motor pools under transmitter assumptions.
The two sources do not establish homologous individual sensory cells.

Use exact FANC roots in the [published cross-dataset assignments](https://github.com/flyconnectome/2023neckconnective/blob/94637d7d82920234ef0bfdbf383c000e74a8b45a/Supplemental_files/Supplemental_file13_other_MANC_FANC_matching.tsv)
as *partners* of the sensory cells. The primary comparison uses
left T1 intrinsic neurons with a unique numeric MANC ID, a unique
MaleCNS partner by the predicted MANC field and compatible type,
side and neuromere. Also show a comparison grouped by matching T1L
MANC type, which does not need an individual identity. Keep forward
and returning connections separate. Neither a root absent in another
revision nor a missing individual assignment is evidence of no contact.
Use no motor cell as the criterion. Keep all valid contact records,
without a confidence or count cutoff.

There is one left ProLN SNpp50, three left SNpp51 and only SNpp51
on the right of this pair. Measure the left association where both
types are represented. Test the hook pair SNpp41 and SNpp39 in
parallel. Compare 51 and 39 to extension, and 50 and 41 to flexion.
These are alternative assignments, not facts. Do not substitute
missing right neurons. An inference about right T1 would require
an additional transfer across sides.

## Test

For each partner j, write (Eⱼ,Fⱼ) for the two contact counts in
one reconstruction. For every pair of partners j,k form

    d = Eⱼ Fₖ − Eₖ Fⱼ.

This compares their relative extension enrichment without dividing
by a possibly absent input. Its sign survives arbitrary positive
factors per sensory class and per partner. Swapping the classes
reverses it. This is a necessary comparison if relative ordering is
conserved across specimens. It does not assume equal total contacts.
Report both orientations and ties. Conflicting strict signs rule out
an exact conserved ordering for either assignment, even if a majority
favours one of them. A consistent strict comparison only supports
one assignment under the stated assumption. Repeat the logic with
zero counts treated as missing evidence. Shared partners and pairs
of partners are correlated, so no binomial test or confidence claim.
Report the sensitivity to dropping each partner. An ordering resting
on a single partner is insufficient to establish cell identity.

## Archived run of 29 December 2026

The [executed revision](https://github.com/TryDotAtwo/mukha/blob/465a2338b820f3c34bd0039797d7573e74cbbf50/simplified_flight/feco_anchors.py)
reported 124 individual matches. Five candidates differed in type,
segment or side, three had no prediction and two had several.
The table preserves all downstream partners printed in the run log
with nonempty input on both sides of the comparison. FANC columns
give extension then flexion. MaleCNS columns give SNpp51 then SNpp50
for claw and SNpp39 then SNpp41 for hook. All entries are contact
counts. The grouped comparison printed the same counts by type.

| Class | FANC root | Type | FANC | MaleCNS |
|---|---|---|---:|---:|
| Claw | 648518346501071209 | IN03A004 | 54, 0 | 37, 0 |
| Claw | 648518346499888197 | IN09A003 | 6, 32 | 1, 4 |
| Claw | 648518346484661507 | IN13A001 | 0, 8 | 1, 4 |
| Claw | 648518346489565548 | IN13A006 | 142, 0 | 154, 0 |
| Claw | 648518346500132614 | IN13A009 | 7, 198 | 0, 12 |
| Claw | 648518346490196954 | IN13A014 | 56, 0 | 23, 0 |
| Claw | 648518346495840418 | IN16B014 | 0, 4 | 0, 2 |
| Claw | 648518346489023210 | IN16B041 | 0, 16 | 0, 1 |
| Claw | 648518346479396796 | IN17A041 | 4, 0 | 2, 0 |
| Claw | 648518346501414166 | IN19A005 | 0, 4 | 1, 0 |
| Claw | 648518346510192422 | IN19A007 | 4, 0 | 22, 0 |
| Claw | 648518346524262149 | IN19A008 | 53, 0 | 24, 0 |
| Claw | 648518346526360791 | IN21A004 | 54, 0 | 87, 1 |
| Claw | 648518346481651905 | INXXX464 | 0, 42 | 0, 9 |
| Hook | 648518346501414166 | IN19A005 | 18, 0 | 27, 0 |
| Hook | 648518346481710273 | IN19A011 | 0, 6 | 1, 0 |
| Hook | 648518346498412564 | IN19A015 | 0, 61 | 0, 5 |
| Hook | 648518346479956886 | IN20A.22A005 | 0, 37 | 0, 1 |

Both matching methods gave 46 forward, 4 swapped and 41 tied
comparisons for claw. All four conflicts involved IN19A005. Hook
gave 2 forward, 0 swapped and 4 tied. In both classes there were
no informative pairs requiring positive values in all entries,
and no common upstream partners in this comparison. No assignment
was changed.

These are the recorded counts, not a copy of the full intermediate
JSON. To regenerate that deterministic table, use the staged MaleCNS
graph, the original `feco_annotation_table.csv`,
`feco_downstream_connections.csv` and `feco_upstream_connections.csv`
from the [pinned source manifest](../../reports/feco_reference_sources.json)
and supplemental file 13 linked above saved as `match.tsv` beside them.

```sh
python -m simplified_flight.feco_anchors resources legbridge feco_anchors.json
```
