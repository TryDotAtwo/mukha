# Near-field optics and vertical pathway coverage

The original cockpit places both cameras at the body origins in [FlyMimic](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml#L137-L155). Compare an explicit eye-mass origin, rotated with each body. Preserve the reference cabin centre, display, eye axes, gravity, neural and optical clocks. First reproduce the saved image, receptor fluxes and actual control at each time in [the two-frame experiment](PITCH_MOLECULAR.md). Its zero muscle activation justifies replaying only the physical states.

Apply two angular light samplers to both geometries. The baseline interpolates the single axis. The second uses a Gaussian with 4.2° full width at half maximum from a [wave-optics estimate](https://pure.rug.nl/ws/portalfiles/portal/6670631/2003JCompPhysiolAStavenga2.pdf#page=12), on the sphere weighted by exact pixel solid angles. This is a sensitivity test. It does not recover fine features omitted at rendering or identify an individual optical acceptance function. For the two tilts compare the contrast vector norm, cosine to the original and fraction of original contrast energy reversing sign. For the first exposure also give sum of squared differences in square roots of expected photon counts. Under independent Poisson absorption the affinity of the two count distributions is exp(−distance²/2). This ideal optical bound is distinct from decoding.

Independently join [Zhao's lens geometry](https://github.com/reiserlab/eyemap_T4/blob/99d2a43123db636cedb55af9ff31a59657e7d17e/proc_eyemap.R#L24-L38) to the [registered column rays](RAYS.md) only for a unique direction on the same side within rounding of all three original components at six decimal places. No nearest neighbours. Matching directions provides an upstream anatomical hypothesis. A male specimen's pose and individual neural superposition are still separate issues.

Before changing any transmission, enumerate the original and side-independent vertical excitatory and opponent routes by endpoint type and upstream family. Preserve the old branch if the broadened family does not include every prior edge. Report labels, contacts and coverage before looking at responses.

## Measured sensitivities

[Run 52138342117](https://github.com/TryDotAtwo/mukha/actions/runs/52138342117/job/161221148655) reproduced both saved panoramas, the receptor rates and vehicle commands for each pose. The original baseline was 0.007778 mm. The mass-centre pair was 0.608338 mm and the two mesh geom origins were 0.623312 mm apart. The world coordinate reconstruction differed from MuJoCo xipos by at most 2.78e−17 mm.

| Origin and angle profile | Relative contrast norm | Cosine | Reversed share of original squared contrast | First-frame squared root-count distance |
| --- | ---: | ---: | ---: | ---: |
| Body, single ray | 1 | 1 | 0 | 757.04 |
| Body, 4.2° | 0.61757 | 0.89535 | 0.00053 | 382.51 |
| Eye mass, single ray | 0.51253 | 0.41327 | 0.26217 | 298.91 |
| Eye mass, 4.2° | 0.32992 | 0.44835 | 0.45451 | 151.38 |

The observed contrast depends strongly on placement. Mass centres are explicit geometric controls. At source rounding only 97 left and 99 right directions joined exactly, covering 94 of 727 registered columns and 323 of 3,012 cells in the existing rig. Check the archive QC indices before interpreting any additional match.

The right-only input to T5 had 17,127 Tm→T5 pairs. All vertical endpoints together have 75,757, including the originals. The 986 right and zero left T5 targets grow to 1,657 and 1,665. T4d→VS has 4,574 pairs (51,016 contacts), T4c→LPi3-4 has 5,803 (77,453), all with annotated ACh sources. In the previous full profile these T4 pairs carried point spikes only.
