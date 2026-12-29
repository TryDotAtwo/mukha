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
