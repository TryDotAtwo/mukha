# Is a measured foreleg spike a calibrated drive?

Use [Azevedo et al., Fig. 4A,B](https://doi.org/10.7554/eLife.56754)
and the [analysis release](https://zenodo.org/records/4527659).
The displayed one- and two-spike responses belong to **flexors**. The
right motor cell 815678 active in the earlier run is an **extensor**.
Consequently the experiment can constrain the measurement process and a
future flexor prediction. It cannot choose the gain or decay of cell 815678.

Before comparing peak summaries, read the original vector vertices with
the panel clip. Use the ordinate difference from the average of the last
four available displayed pre-spike vertices, or all such vertices when
fewer are visible. Report how often the four frames used in the author
scripts are unavailable. The alternative reference is the last pre-spike
sample. For each visible trial take the maximum upward sampled displacement
after the alignment line, excluding any clipped endpoint. Use the panel's
vertical scale. Convert to the magnitude of the spring term alone with
the probe calibration, keeping the acceleration and damping terms
unresolved. Report the ratio of mean two-spike to mean one-spike
displacement and the sensitivity to baseline. The traces in each example
are repeated trials. No inference about between-fly variability or a
fixed inter-spike interval follows from them.

The time bar and the nominal 170 frames/s disagree when applied to adjacent
vertices. Report conditional time to sampled peak using the bar, the
nominal cadence and the common 140 ms window in the plotting scripts
when applied to the unclipped extent. This last scale assumes a common
horizontal mapping. Never assign kinetics by choosing whichever clock
supports motion. Only calibrated spike and camera times can resolve it.
