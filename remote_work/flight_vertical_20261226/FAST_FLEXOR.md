# Which motor unit could drive the primary fast tibia flexor?

## Independent selection before opening the motor rows

Both nerve-filtered primary flexors in the molecular session have
empty assignments. All ten T1 tibia flexor candidates lack curated
groups. Pooling them would collapse distinct units onto a tendon
modelled as the [fast flexor](https://arxiv.org/html/2509.06426v1#S3.SS2).
Their predicted MANC matches alone do not establish unit identity.

[Azevedo et al., Fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11348827/)
report a selective input from GFC4 to the largest front-leg flexors in
FANC. [Appendix A12](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=33)
identifies the largest primary flexor as fast. Test whether the relation
transfers to the pinned male graph. Use every GFC4 by annotation,
both sides, with GFC2 and the extensor pool as specificity observations.
List every nonzero edge into the front motor pool. Do not set a minimum
synapse count. Productive discrimination would be one directly targeted
primary flexor per side, without an ipsilateral or contact-count filter.
If several receive input, keep all candidates and report whether there
is a unique leader across every nonnegative assignment of source activity
(with any ties reported). Dominance of the weighted contact sum would
not prove identity.

For a separate anatomical comparison, rank each side's primary flexors
by total incoming contact count and total length of the available
official skeleton. Report a truncated-cone volume proxy only if radii
are populated. These are proxies for cell size and cannot establish
which fibres a central axon innervates. Report the projected activity
on both archived untrained histories to decide whether a new mechanical
run could resolve the assignment. A silent input cannot distinguish
two projections from rest. No muscle is enabled based on pitch success.

## MaleCNS v1.0 result

[Analysis](../../simplified_flight/gfc_flexor.py) ·
[Derived contacts, archived responses and skeleton statistics](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/5a5c670f18c1c38ebd7cff4fc9930b634eb6190d/flight/fast-flexor-20261229)

The eight GFC4 reach five of five left primary candidates and four of
five right. They also supply six contacts to the T1 tibia extensors
and two to accessory tibia flexors. None of the ten GFC2 has a direct
contact to a cell in the front inventory.

| Side | Largest by input count, SWC length and volume proxy | All inputs | GFC4 inputs | Leader by total GFC4 |
|---|---:|---:|---:|---:|
| Left | 807165 | 3115 | 13 | 809912 (31) |
| Right | 810098 | 2147 | 35 | 810098 (35) |

There is no componentwise leader across GFC4 sources on either
side. For example 813974 supplies one contact to 810098 and three
to 821635. The skeleton of 810098 has two roots. Size and connectivity
narrow hypotheses but leave peripheral motor unit identity open.

All ten primary candidates and all labelled GFC4 and GFC2 were
silent for both original 350 ms untrained pitch histories. Every
assignment therefore gives the same zero primary input when replaying
those histories from rest. Changing the tendon map cannot distinguish
these hypotheses on those data. A registered axon or a matched
recruitment recording that distinguishes fast and slower units could.

Run `python -m simplified_flight.gfc_flexor INPUTS ARCHIVE_DIR SWC_DIR`
with the staged graph and `visual-sustained.zip`. For each candidate
place the official skeleton from its recorded URL and generation in
`SWC_DIR/<body>.swc` and the result's `skeleton.source` object in
`SWC_DIR/<body>.swc.json`. The code checks body and digest on read.
