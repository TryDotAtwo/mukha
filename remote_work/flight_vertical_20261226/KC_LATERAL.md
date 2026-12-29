# Does fast lateral excitation account for early γ activity?

[Manoim et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/)
report lateral axonal cholinergic modulation through mAChR-B.
[Our coarse ROI assignment](../../reports/malecns_kc_lateral_contact_rois.json)
places 413,441 of 507,343 γ→γ contacts in gL(L/R). The sign model
currently delivers one fast point current per excitatory contact there.
A cholinergic annotation does not identify the contribution of this
specific fast channel at an axon. Muscarinic modulation can coexist
with an ionotropic current.

## Prospective intervention

Reuse exactly the two [135 ms histories](TEACHER_BACKGROUND.md). Close
the recurrent dynamics of all Kenyon cells, both APLs and the two PPL101
cells. Keep every outside point train unchanged, including the activities
of MBONs. Check all internal spike IDs and times and both teacher voltages
against the archived originals before interpreting any intervention. Local
KC→MBON release is outside these target rows.

Suppress only the fast **positive** contribution of γ→γ contacts in the
broad gL ROIs. Preserve other contacts in a mixed pair. Compare with the
limit removing the fast positive component on all γ→γ contacts. If
the latter leaves activity, inspect the direct dependency on other
KC classes rather than fitting a gain. Keep the original graph and
contact counts. No added inhibitory current. Follow the normal APL
branch including feedback from changed KCs, delayed release, inhibition,
reset and loss during refractoriness. Read the first changed internal
spike, active fractions, population spike totals and both teacher trains.
A reduction in both PPL101 cells in the gL condition under both APL
modes would point to this transfer as a shared dependency. An unchanged
teacher output directs attention upstream or to another connection.

The perturbation asks about the existing fast path. It is not a
replacement model of mAChR-B or a result on learning. External feedback
is held fixed after the first divergence. These histories share a starting
pose and cannot test a different visual angle or an independent fly.
