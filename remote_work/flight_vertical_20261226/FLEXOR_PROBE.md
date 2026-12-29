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

## Results

[Source and command](../../simplified_flight/flexor_probe.py) / [measurements](../../reports/flexor_probe.json).
Run `python -m simplified_flight.flexor_probe azevedo.pdf` with PyMuPDF.
The reader also accepts no arguments and fetches the original author PDF.
The path indices refer to that single PDF, never to graphs or runtime choices.

| Example | Trials | Peak displacement, mean ± trial SD, µm | Mean spring term, µN | Median time to peak in ms, bar / nominal cadence / script window |
|---|---:|---:|---:|---:|
| Fast, one spike | 31 | 54.26 ± 2.65 | 12.12 | 22.54 / 15.72 / 17.92 |
| Fast, two spikes | 10 | 79.64 ± 5.91 | 17.79 | 37.38 / 26.09 / 29.73 |
| Intermediate, one spike | 45 | 4.27 ± 1.42 | 0.95 | 23.29 / 17.35 / 17.40 |
| Intermediate, two spikes | 47 | 6.64 ± 2.85 | 1.48 | 39.75 / 29.61 / 29.70 |

Mean peak ratios are 1.468 and 1.553. Using only the last visible pre-spike
vertex gives 1.468 and 1.534. No peak was at the last visible vertex.
124 of 133 trials have fewer than four visible pre-spike vertices.
The plotted frame spacing is 8.43 and 7.90 ms by the bars, 6.70 and
5.90 ms using the author scripts' window and 5.88 ms from the caption.
Even the last two scales disagree for the fast example.

The [calibration script](https://github.com/tony-azevedo/FlyAnalysis/blob/c68159f1f7a4ecc957c708ae8411fd2550482f63/Records/Azevedo_2020_Records/Methods_BarRelaxation.m#L459-L471)
gives stiffness 0.2234 N/m, mass 0.1702 mg and damping 0.1377 × 10⁻³ kg/s.
It yields a 2.47 ms free-decay envelope (2m/c), consistent with rapid
relaxation. Treating the numerical damping value as 0.1377 kg/s would
change it by 1000× and yield an overdamped system. The
[quick display](https://github.com/tony-azevedo/FlyAnalysis/blob/c68159f1f7a4ecc957c708ae8411fd2550482f63/quickShow/EpiFlash2T/EpiFlash2TForceProbeForce.m#L57-L74)
also uses the mass in the velocity term. We do not know whether this
display was used for any published force values.

For probe displacement y the applied force is m y″ + c y′ + k y.
Even at a true peak, y′ vanishes but y″ need not. The damped free
frequency is 170.60 Hz, exceeding the nominal camera Nyquist limit
of 85 Hz. If samples were instantaneous, adding a smooth bump inside
a frame gap, with zero endpoint values and derivatives, preserves all
samples while changing the integrated inferred force by k times the
area of the bump. Unknown exposure averaging is another missing input.
A late or attenuated peak is compatible with distinct spike intervals
and unknown muscle and load dynamics. No excitation decay follows.

The next distinguishing observation is a spike-aligned right T1 extensor
response with known load, pose and identified motor unit. The
[existing command criterion](../../simplified_flight/motor_transfer.md)
applies to corrected excitation. A force record alone needs the instrument
and muscle response to infer that quantity. The flexor examples cannot
choose the sign of the extensor command.
