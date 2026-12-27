# What the pitch signal reaches

[Public data and plots](https://github.com/TryDotAtwo/mukha/releases/tag/visual-columns-20261227) · [Inputs and runs](column_manifest.json) · [Full physical call](../../simplified_flight/cockpit_molecular.py) · [Direction test](../../simplified_flight/vertical_frequency.py)

The two pitch starts produce distinct receptor, T4/T5 and VS trajectories. Both branches contribute to the difference in VS. The six motor outputs were silent. The model also fails the prespecified direction test. These are early sensory observations. The animal has yet to demonstrate active pitch correction.

## Physical exposure

The [registered camera](COLUMN_CAMERA.md) uses the [anatomical join](EYE_GEOMETRY.md). Of 3,132 eligible receptors, 3,012 have published directions. The exact lens carrying each individual rhabdomere under neural superposition is unresolved. In the [raster trial](https://github.com/TryDotAtwo/mukha/actions/runs/52139575930/job/161225109525), doubling the 96 × 192 grid changed the contrast vector by 59.8% of its refined norm. Its [independent replay](https://github.com/TryDotAtwo/mukha/actions/runs/52141162287/job/161230230806) failed exact equality at tick 145, VS 10037, by one FP64 spacing. R matched exactly, the largest difference across the monitored cells was 1.42e−14 mV. Matching step boundaries gave the same discrepancy. The cause remains open. No branch conclusion is drawn from that trial.

The [continuous trial](https://github.com/TryDotAtwo/mukha/actions/runs/52141420032/job/161231086884) uses a different photon stream on the same graph with 167,216 objects, 25,587,572 pairs, 766,586 graded pairs including L2 return, spatial APL disabled, induction off. [Protocol](CONTINUOUS_PHOTONS.md) · [camera](../../simplified_flight/continuous_photons.py). Conditional on the frozen scene in a frame, draw uniform-white Poisson events for each 0.1 ms tick and cell. For a = 4 log(2)/FWHM², a Rayleigh proposal proportional to θ exp(−aθ²) with acceptance sin(θ)/θ on [0,π] gives the desired angular density per solid angle. Redraw the angle on rejection. Trace the resulting direction from the assigned lens against the actual geometry. Thin once by linear mean RGB. The marked process has the desired law for this model without a spatial raster. The pilot receives ordered absorptions with times and uniformly drawn microvilli. Scorer labels stay outside the packet.

| Per 40 ms | −12° | +12° |
| --- | ---: | ---: |
| Absorptions, 3,012 lit cells | 48,257 | 48,545 |
| Spontaneous chemical proposals | 1,801 | 1,801 |
| Motor spikes, total point events | 0, 0 | 0, 0 |
| Maximum absolute applied pitch control | 0.00009912 | 0 |

Initial checkpoint, luminous proposals, Gq proposal clocks and physics are paired. Both eyes were exposed twice. The passive stick can move without motor activation. Counts per body and exposure agree with the actual transducer. Across both frames 4,582 absorptions differ, of which 2,181 stay within the attitude display, 936 within the window and 118 within the other gauges. Another 1,347 cross a region boundary. This is an optical attribution at common random marks. It cannot by itself assign neural activity to any instrument.

The angular width of 4.2°, nominal white of 10,000 absorptions/s per cell, RGB weighting and 20 ms held exposure remain assumptions. [Juusola et al.](https://elifesciences.org/articles/26117/figures) report widths of the voltage response under adaptation. They would constrain the combined optics and transducer after conditioning. [Juusola & Hardie](https://pmc.ncbi.nlm.nih.gov/articles/PMC2232468/) calibrated backgrounds in effective photons. The simulated cabin lacks this calibration.

## Conditional pathway attribution

[Code](../../simplified_flight/vertical_channel.py). The same-process intact boundary replay recovered every monitored voltage sample in 10,037 cells at both starts. Holding release at rest on the specified direct outputs left all 687 L2 source traces identical and no point spikes arose. The test fixes the receptor history. It preserves indirect LPi recurrence. It does not ablate all outputs of a cell.

| Phasic drive held | Maximum absolute difference in VS, nV | Joint norm across cells and samples, nV |
| --- | ---: | ---: |
| None | 8.9385 | 31.9818 |
| T4 | 11.2319 | 48.3175 |
| T5 | 20.1699 | 79.8043 |
| T4 and T5 | 0 | 0 |

The joint norm is below either individual norm. The two branches partially cancel. The norm of the factorial interaction is 0.00199 nV. This observation concerns two physical starts and a single paired random history.

## Direction from the registered input

[Protocol and equation](VERTICAL_FREQUENCY.md) · [Solve](https://github.com/TryDotAtwo/mukha/actions/runs/52141700154/job/161231947495). For a unit infinitesimal amplitude at the registered R boundary, take the preferred minus opposite first-harmonic magnitude for each cell, then average by population. Units below are µV per mV at 1 Hz. The comparison scale from the assembled systems is below 0.000026 µV/mV for each listed mean at 25°. No waveform comes from the controller.

| Type and side | Cells | 25° intact | 25° LPi→T held | 30° intact | 30° LPi→T held |
| --- | ---: | ---: | ---: | ---: | ---: |
| T5c left | 862 | +0.0353 | +0.1579 | −0.0269 | +0.1445 |
| T5c right | 858 | −0.7010 | +0.5944 | −0.7801 | +0.5411 |
| T5d left | 812 | +0.0571 | +0.1255 | −0.2717 | +0.1159 |
| T5d right | 808 | −0.3316 | +0.1478 | −0.9973 | +0.1460 |

The expected positive sign fails on the right at 25° and all four groups at 30°. Cells are heterogeneous. In right T5c for instance, 484 cells have a positive resolved difference, 345 negative, and 29 unresolved, yet the mean is negative. The prescribed hold removes the reversed means. That dependence implicates the assumed LPi return together with the upstream signals. It cannot justify deleting anatomical pairs or selecting between conductance, terminal location and input timing. Under uniform R drive the mean Tm9 phase trails Tm1 by only 1.31° at 1 Hz. Earlier [flash observations](tm_observations.json) already indicated compressed latency differences.

The qualitative expectation comes from [Wienecke et al., Fig. 2C](https://pmc.ncbi.nlm.nih.gov/articles/PMC6107374/#F2). Full-contrast, optical reporter, mixed T5 samples and field of view preclude a numerical pass from this derivative. The next comparison should isolate temporal filtering from local axonal feedback using independently constrained input kinetics and a measurement at the actual compartment. The [downstream sign check](BILATERAL_VERTICAL.md) is a separate intervention.
