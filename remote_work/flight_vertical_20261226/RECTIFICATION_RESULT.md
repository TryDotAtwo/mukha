# Motor response to an R pulse and two T5 tests

[Archive](https://github.com/TryDotAtwo/mukha/releases/tag/visual-response-20261228) · [Motion data](https://github.com/TryDotAtwo/mukha/releases/download/visual-response-20261228/visual.png) · [Model](https://github.com/TryDotAtwo/mukha/releases/download/visual-response-20261228/response.png)

## Motor recruitment on the complete graph

[Protocol](AMBIENT_RESPONSE.md) · [source](../../simplified_flight/ambient_response.py) · [job](https://github.com/TryDotAtwo/mukha/actions/runs/52407528234/job/162111147983)

Both recorded prefixes matched every observed voltage numerically for 400 ticks under a common 25 °C VP2 drive. The 3,012 R voltages were then clamped to rest while neural dynamics continued to 350 ms. The background transfers rates from another preparation. No sign substitution for unclear sources, induction, spatial APL or continuing vision.

| Arm | Events | First spike (ms, body, type) | Motor times (ms, 815678 only) | Peak change in applied pitch | Final change in absolute error |
|---|---:|---|---|---:|---:|
| R at rest | 120001 | 78.9, 70171, TRN_VP2 | none | 0 | 0 |
| −12° | 118085 | 64.0, 21401, Pm4 | 228.8, 312.9, 341.1 | 0.016583 | +0.000648° |
| +12° | 119441 | 63.8, 28843, Pm4 | 204.8, 314.1 | 0 | 0 |

The first between-pose descending spike difference was DNp31 10264 at 102.7 ms. PPL101 11900 differed at 141.2 ms. The physical replay of the negative arm moved the stick by up to 0.009006 rad relative to background and worsened the error. No flexor fired. Background and motor-off share one replay per pose because their schedules are identical. Continue molecular vision past 64 ms to distinguish onset from imposed offset. This result does not identify a VS pathway or memory.

## Graded circuit

[Equation](VERTICAL_RECTIFICATION.md) · [source](../../simplified_flight/vertical_rectification.py) · [job](https://github.com/TryDotAtwo/mukha/actions/runs/52146566090/job/161247485339)

At both cardinal fundamentals all four T5 side and subtype means favored the opposite direction, including the control with LPi axonal modulation held at rest. Values are local signed mean coefficients in nV per squared mV of sinusoidal R voltage amplitude.

| Subtype and side | Cells | 3.125 Hz | Held | 0.78125 Hz | Held |
|---|---:|---:|---:|---:|---:|
| T5c_L | 862 | -77.36 | -1.68 | -31.89 | -1.06 |
| T5c_R | 858 | -262.39 | -26.90 | -53.01 | -10.86 |
| T5d_L | 812 | -80.85 | -9.36 | -41.10 | -3.18 |
| T5d_R | 808 | -250.81 | -6.02 | -56.58 | -2.66 |

At 3.125 Hz release curvature contributes −200.39 and −214.51 on the right. The voltage shunt contributes −41.61 and −69.07 on the left. These are contributions propagated through the entire graded network. Individual signs vary, several medians lie near zero and all rows are included. At 25° both right-hand second-order means are positive despite negative F1 gaps.

The 23,467 unknowns are graded ancestors of the observed cells. The two Jacobians differ by at most 6.25 × 10⁻¹⁷. The largest propagated residual-only scale on the four primary solves was below 0.00049 nV per mV² for one term and direction. This checks the assembled equations. It excludes uncertainty in anatomy, physiology and viewing assumptions.

## Recorded moving and isolated gratings

[Matching rule](T5_STATIC_PAIRS.md) · [source](../../simplified_flight/t5_static_pairs.py) · [job](https://github.com/TryDotAtwo/mukha/actions/runs/52406595727/job/162108001184) · [Gruntman, Romani & Reiser (2019)](https://doi.org/10.7554/eLife.50706) · [original files](https://github.com/reiserlab/T5ConductanceModel/tree/fe52053dda84d49a124e6c1f141dd461eba9630c)

The moving and flashed stimuli use the same four OFF and four background pixel pattern. The second-frame motion response was smaller than the sum of isolated responses in 41 of 44 recording × direction × speed comparisons. There are 11 recording IDs with both speeds measured on each. Positive residual denotes a larger motion response than the sum. Values are in the deposited voltage units.

| Positions | Step (ms) | Records | PD residual | ND residual | Measured PD−ND | From flashes | Residual PD−ND |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | 40 | 5 | -2.396 | -3.514 | 0.837 | -0.282 | 1.118 |
| 9 | 160 | 5 | -7.099 | -5.878 | -0.978 | 0.244 | -1.222 |
| 13 | 40 | 6 | -2.199 | -2.412 | 0.154 | -0.059 | 0.214 |
| 13 | 160 | 6 | -8.082 | -8.552 | 0.265 | -0.204 | 0.469 |

Before motion the mean gaps were 0.361, −0.094, 0.089 and −0.024, respectively. The absolute second-frame direction residual exceeds that of the first in 4/5, 1/5, 6/6 and 4/6 records. Common compression is clearer than its directional asymmetry. In the 9-position 160 ms group the negative second-frame gap becomes positive over a [complete cycle](CABLE_RESULT.md). Stronger ND suppression cannot be assumed universally.

Eight complete frames are supported at 40 ms and five at 160 ms. Longer tails are unavailable. The widths correspond to different cells. Local preferred axes do not identify a MaleCNS hemisphere or body. Adaptation, averaging and trial variability can contribute. The measured rectangular-cycle mean and the derivative for a steady sine differ as observables. Neither identifies terminal voltage, retinal gain or receptor kinetics. No parameters changed.
