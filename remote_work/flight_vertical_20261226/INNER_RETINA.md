# R7 and R8 in the pitch scene

The [conditional KC replay](VISUAL_CONTACT_ACCESS.md) identified two missing
links. Initializing the receptors from a registered scene and transmitting
a signal to aMe12 require separate measurements. [Code](../../simplified_flight/inner_axes.py).

## Anatomical and optical access

The fixed [MaleCNS workbook](https://github.com/flyconnectome/2025malecns/blob/67767d2233657983993ff6c2be48e836a935863c/supplemental_data/optic-column-type-assignments-v1.0.xlsx)
adds 2,628 author column assignments for R7/R8 to otherwise empty hex
fields in the graph. Only an exact side and hex key in the
[eye atlas](https://github.com/artxz/eyemap-archive/tree/637b743100ed6ffd4c5f078fcec1cb85c1c5e081/docs/data/eyemap_mcns_f20240701)
and a unique matching [micro-CT lens](https://github.com/reiserlab/eyemap_T4/tree/99d2a43123db636cedb55af9ff31a59657e7d17e/data/microCT)
are used. That gives 2,606 axes. This cross-specimen registration does
not make the ray a measured receptive field in the male. Unmapped cells
are unknown. The 85 ambiguous R7/R8 identities remain ambiguous.

Replay of the two muscle activation histories reproduced the vehicle
samples and both stereo images at every one of the 18 exposures per
episode. Each central ray was traced from its lens using the same physical
scene. A second comparison holds the anatomical eye poses and cockpit
fixed at each initial pose, varying only the initial craft state. No
replay value enters the brain.

| Type | Graph | Registered | Direct aMe12 contacts covered / total | Rays changing in any recorded frame |
|---|---:|---:|---:|---:|
| R7p | 332 | 332 | 680 / 680 | 14 |
| R7y | 482 | 482 | 23 / 23 | 23 |
| R7d | 82 | 71 | 18 / 18 | 0 |
| R7 unclear | 404 | 403 | 235 / 235 | 37 |
| R8p | 330 | 330 | 1,634 / 1,634 | 13 |
| R8y | 481 | 481 | 48 / 48 | 23 |
| R8d | 76 | 65 | 22 / 22 | 0 |
| R8 unclear | 442 | 442 | 396 / 396 | 53 |
| R7/R8 unclear | 85 | 0 | 0 / 9 | unresolved |

For fixed linear nonnegative spectral primaries and a receptor normalized
to white, a central-ray contrast is a convex combination of the three
channel contrasts. Its extremal values are the channel minimum and maximum.
At the negative pose, switching from −12° to +12° changes 7 R8p rays,
including 2 strictly brighter, 2 darker and 3 with a spectrum-dependent sign.
At the positive pose the corresponding counts are 12, 3, 5 and 4.
These changes are all through the window. No R8p central ray sees
the attitude patch at either initial pose. This does not constrain
off-axis sensitivity. Some unclassified R8 do see the patch. The scene
does not specify absolute spectral radiance. A relative ERG curve from
[Sharkey et al.](https://doi.org/10.1038/s41598-020-74742-1) cannot
supply the missing aperture or single-cell photocurrent.

## Choosing a transfer rule before reading the pulse ratios

A single histamine sign cannot implement reported cholinergic activation
of the AMA population. A simple resource process is cheaper and much
less underdetermined than a detailed vesicle model. Before choosing it,
use [Xiao et al., Fig. 5f](https://doi.org/10.1038/s41586-023-06681-6)
to test its entire parameter class. The qualitative result is known.
The figure and Supplementary Table 2 identify WT and HO, five recordings
from five flies per group. Do not transfer the CHO designation from
the nearby entrainment experiment. The group pools AMA types. In
particular, the result cannot identify an individual aMe12 or a single
R8→aMe12 contact.

Assumptions for the candidate are identical flashes, full initial
resource, the same nonnegative weights across frequencies and a measured
peak proportional to available resource. Let d be 1 minus availability.
A flash maps d to v + k d with v,k nonnegative and v + k ≤ 1.
For instance, first-order consumption and recovery during a constant
pulse satisfy this condition. Dark recovery during the gap g multiplies
the deficit by q = exp(−g/τ). At 470 nm and 100 ms light,
g = 1/f − 0.1 seconds. For the peak at pulse 50 relative to the first,

```
D(g) = 1 − P50/P1 = v Σ(j=0..48) k^j exp(−(j+1)g/τ)
```

D lies in [0,1], is nonincreasing and convex in g, and is log-convex
by Hölder's inequality. This remains true for arbitrary nonnegative
mixtures of these recoveries with fixed weights, including cells
normalized separately. The proof is about the observed peak under those
assumptions. Changing baseline, pulse-dependent adaptation, additional
dynamics after release or a different observable can break the premise.

Read both curves at every displayed frequency from the vector figure.
Check the ordinate label against the ratio direction and report ambiguity
if present. Use all ordered pairs and ordered triples in gap time for
range, monotonicity, convexity and log-convexity. Check means, a plotting
interval and the plotting interval expanded by the displayed SEM
separately. A violation is robust to a box only if even the most favorable
endpoints cannot satisfy the inequality. Account for any unresolved
horizontal coordinates. Report where the test is inconclusive. SEM
is descriptive, not a simultaneous confidence interval. Passing these
necessary tests would not validate this model. A robust shape failure
would preclude explaining those means with independent recovering
pools under the stated readout. No tuning to the pitch histories.

### Result on the printed curves

[Source code](../../simplified_flight/ama_recovery.py) ·
[Aggregate evidence and eye trajectories](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/6deba3396df36fc37bfc517f2afac1fd14f9224d/flight/inner-optics-20261229)

The original PDF is available from [PMC](https://pmc-oa-opendata.s3.amazonaws.com/PMC10651484.1/PMC10651484.1.pdf#page=7).
The vector coordinates of the flash frequency axis are in Hz. Do
not round the protocol to nominal frequencies for this calculation.
The traces, response decline described in the text and orientation of
the curves support reading 'Ratio' as peak 50 divided by peak 1.
The figure lacks an explicit numerator, raw traces and trial-level
definitions of the peak, so the comparison is conditional on this reading.

| Frequency coordinate, Hz | WT ratio ± plotted SEM | HO ratio ± plotted SEM |
|---:|---:|---:|
| 5.000 | 0.339 ± 0.022 | 0.000, bar absent |
| 1.992 | 0.788 ± 0.016 | 0.174 ± 0.016 |
| 0.996 | 0.940 ± 0.020 | 0.503 ± 0.047 |
| 0.487 | 0.960 ± 0.020 | 0.880 ± 0.022 |
| 0.191 | 0.976 ± 0.018 | 0.971 ± 0.024 |
| 0.085 | 1.011 ± 0.022 | 0.989 ± 0.013 |

Marker centres come from connected lines checked against the filled
squares. The outer reading interval includes half the square width or
height, half an axis stroke and the middle tick residual, over the tick
span reduced by the stroke width. This is approximately ±0.194 Hz and
±0.0213 ratio. A missing SEM gives the full physical range in the
SEM-expanded comparison. A zero-gap endpoint D(0) ≤ 1 is an additional
mathematical check, reported separately from the measured triples.

* WT has one central ratio slightly above 1. The inconsistency disappears
  with plotting uncertainty. No robust shape violation.
* For HO, five measured triples violate log-convexity at the central
  coordinates. Fix the printed frequencies but allow both vertical
  reading error and one plotted SEM. On the 5.000, 1.992, 0.487 Hz
  triple the middle deficit is at least 0.7894. The highest log-convex
  interpolation of the other two is 0.7446, even allowing the full
  physical range at 5 Hz. These figures round the lower limit down
  and the upper limit up. With uncertain horizontal coordinates the
  measured-triple contradiction disappears. With plotting intervals
  alone some zero-gap extensions still fail. **No contradiction survives
  the joint horizontal, vertical and SEM boxes.** Pointwise necessary
  inequalities do not establish the existence of a common fit.

Obtain the actual flash schedule, per-cell baseline and peak definition,
and matched first and fiftieth peak measurements. No recovered time
constant, spectral gain, release scale, or phenotype was assigned to
an individual cell. The historical uniform 470 nm isolated probe
and the ordinary molecular camera have different inputs and transfer
rules. Neither qualifies as a calibrated R8→aMe12 route.

Reproduction on a remote worker with the original graph directory,
FlyMimic body, the [sustained archive](https://github.com/TryDotAtwo/mukha/releases/tag/visual-sustained-20261229)
as `optic/visual-sustained.zip` and the original article as `optic/ama.pdf`.

```sh
python -m simplified_flight.inner_axes resources optic
python -m simplified_flight.ama_recovery optic
```
