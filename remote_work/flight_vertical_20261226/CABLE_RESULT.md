# T5 input placement and voltage evidence

[Generated data](https://github.com/TryDotAtwo/mukha/releases/tag/visual-cable-20261227) · [anatomy plot](https://github.com/TryDotAtwo/mukha/releases/download/visual-cable-20261227/visual.png) · [voltage plot](https://github.com/TryDotAtwo/mukha/releases/download/visual-cable-20261227/response.png) · [run and file index](cable_manifest.json)

## Two separate failures

1. A single voltage for the whole T5 neuron hides large differences in the positions of feedforward and return sites. A passive cable based on the coarse SWC radii does not fix the reversed sign in the six influential examples. The radius assumptions also disagree with the fine segmentation.
2. In an unrelated electrophysiology dataset, complementary starting phases leave a systematic direction-dependent voltage signal. No choice of delays alone breaks the exact phase-sum identity of an affine linear system on the stated input. The recordings include noise. This is a diagnostic of a linear account, not a rejection of the full nonlinear network.

## Which term changed sign?

The [25° results](COLUMNS_RESULT.md) use an infinitesimal retinal voltage amplitude at 1 Hz. Decompose the signed first-harmonic gap by the [squared-magnitude identity](VERTICAL_POWER.md). The following terms are in µV per mV after division by each intact cell's magnitude sum. They add to the intact mean. The direct term uses a different denominator from the stand-alone mean gap with return held.

| Type | Direct | Return | Interaction | Intact mean | Range omitting any one cell |
| --- | ---: | ---: | ---: | ---: | ---: |
| T5c L | +0.1593 | +0.1342 | −0.2582 | +0.0353 | −0.188 to +0.444 |
| T5c R | +0.5967 | −0.1352 | −1.1625 | −0.7010 | −0.929 to −0.441 |
| T5d L | +0.1248 | −0.3708 | +0.3031 | +0.0571 | −0.391 to +0.463 |
| T5d R | +0.1471 | +0.4602 | −0.9390 | −0.3316 | −0.534 to −0.084 |

The negative interaction is sufficient to reverse both right-hand means. The sign persists with only cells whose direct drive was resolved. The small left-hand means are sensitive to one cell. Do not mirror one eye vertically. The [microCT axes](https://github.com/reiserlab/eyemap_T4/blob/99d2a43123db636cedb55af9ff31a59657e7d17e/proc_uCT.R#L35-L81) share the dorsal direction.

## Where the drives enter

The [influence rule](VERTICAL_SITES.md) selected four T5c and two T5d examples after seeing the result. It is not a held-out population. On these cells, 854 named Tm1/2/4/9 contacts are in LO(R), 11 LPi returns and 331 observed outputs in LOP(R). Postsynaptic labels mark 849 of the 854 as dendritic, 5 axonal. The LPi sites are labelled 8 axonal and 3 on the cell-body fibre. All sites project to connected trees. Projection residuals reach 2.07 µm. The 1.40 µm separation in 133411 is especially sensitive to placement error.

A [passive projection](VERTICAL_PORTS.md) tests fixed presynaptic waves and a common tonic load. The [first reconstruction](VERTICAL_COMPLETION.md) missed two Tm3 contacts onto 128423 from 104885 and 111041. Both belong to the existing graded output of the Mi1/Tm3 relay. The corrected computation uses all presynaptic owners and solves only the missing sources and their unrecorded ancestors. Its point discrepancy fell from 0.03994 to 5.78e−15. Use vertical-completion for this cell. Retain the initial vertical-ports record as the incomplete approximation. All six corrected discrepancies are below 2e−14.

| Body | Separating length, µm | Point gap | Passive terminal gap | Voxel / SWC axial conductance interval |
| --- | ---: | ---: | ---: | ---: |
| 119890 | 40.95 | -0.22312 | -0.23642 | 0.000 – 0.170 |
| 128423 | 36.70 | -0.16225 | -0.17345 | 0.065 – 0.272 |
| 130661 | 56.64 | -0.15904 | -0.16864 | 0.000 – 0.851 |
| 132363 | 27.48 | -0.09330 | -0.10008 | clipped |
| 132924 | 40.25 | -0.15101 | -0.15429 | 0.008 – 0.617 |
| 133411 | 1.40 | -0.19983 | -0.20192 | 1.744 – 2.286 |

Here the 25° gaps are mV per mV. The passive test takes the original radius field literally, with cable parameters from the passive subset of [Vieira, Deistler et al.](https://github.com/groschner-lab/ion_channels/blob/c15c9963de9546de8d5f4da1f323fbe13c03abfa/notebooks/fig5/01_generate_data_three_arm_model_new_params.ipynb). The SWC metadata specify [63,63,63] downsampling intervals and the radii pile up at 32 voxels. [Native sections](VERTICAL_SECTIONS.md) show that five midpoints lie outside the labelled body and four sections contain too few pixels for a cylinder centred as proposed. The [finite slab bounds](VERTICAL_SLAB.md) for the 64-step segment give four upper bounds below the corresponding 1D SWC estimate, one lower bound above and one clipped region. The disjoint intervals already exclude a common axial scaling of all those local estimates. A zero lower bound reflects the straight-column certificate only. These finite graph measurements do not identify in vivo resistivity or terminal gain.

## Independently recorded somatic responses

[Complement protocol](T5_COMPLEMENT.md) · [author code](https://github.com/reiserlab/T5ConductanceModel/blob/fe52053dda84d49a124e6c1f141dd461eba9630c/optimize_model.m) · [study](https://elifesciences.org/articles/50706#fig3). The signed gap compares shifts toward larger local stimulus coordinates against the reverse direction, after averaging two complementary starting phases. The paper associates motion from position 1 to 3 with the preferred direction. These coordinates are aligned to the cell, not global elevation.

11 of 17 recordings include moving gratings. The table reports mean signed gaps in the deposited voltage units in three complete cycles, with the author's 25 ms analysis lag. All four group means remain positive at zero lag as well. The 20 and 80 ms conditions in one additional speed series are retained separately in the data.

| Positions | ms per step | Cells | Cycle 1 | Cycle 2 | Cycle 3 | Median pre RMS | Median RMS in cycles 1,2,3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 9 | 40 | 5 | 1.649 | 1.804 | 1.244 | 0.728 | 2.053, 1.684, 1.712 |
| 9 | 160 | 5 | 0.126 | 1.168 | 0.503 | 0.645 | 2.172, 2.349, 2.739 |
| 13 | 40 | 6 | 0.633 | 0.711 | 0.836 | 0.378 | 1.701, 1.533, 1.675 |
| 13 | 160 | 6 | 0.866 | 1.043 | 1.059 | 0.607 | 1.759, 1.896, 1.946 |

The waveform RMS difference exceeds each recording's own prestimulus RMS for all 66 recording × step × cycle comparisons. Cells do not all share the same signed mean, and the cycles and speeds reuse recordings. The 66 comparisons do not provide 66 independent animals. Prestimulus RMS does not bound noise under stimulation. This does not distinguish receptor nonlinearities, synaptic shunts, intrinsic channels or adaptation. An explicit calculation of the directional mean generated by the implemented nonlinear terms would discriminate among candidate model mechanisms. The nominal screen width, field, temporal waveform, location and recording mode must match before a quantitative biological claim.
