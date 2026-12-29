# A pose-dependent physical observation for the neck

[Author PDF, Fig. 1h–i](https://faculty.washington.edu/tuthill/docs/gorko%202024.pdf#page=2)
and [Extended Data Fig. 4a](https://www.nature.com/articles/s41586-024-07222-5).
Use the printed black mean of bilateral CvN7 activation with each of the
two starting postures. Positive is downward. The direction in the
paper is already known. [The linked data repository](https://bitbucket.org/stephenhuston/code_data_gorko_et_al)
returned HTTP 410 from the worker. Use geometric vector coordinates of
the paper. Do not identify plotted trials with animals or impute missing
segments.

Compare cumulative pitch velocity over the published early 80 ms and
the 300 ms stimulation. Clip each polyline at the two time ticks. Report
the integral and an alternative that continues the measured mean velocity
before onset. The latter is one drift assumption. Test whether a single
additive observed trajectory, the same for both starting postures, fits.
The smallest possible larger absolute error is half their absolute
difference by the triangle inequality, attained at the midpoint.
This challenges a fixed *observed* displacement. A fixed muscle input
can still result in different motion through mechanics or feedback.
Neither definition can determine spike-to-force gain without motor
recruitment, initial state, and counterfactual passive movement.

## Result and decision

[Reader](../../simplified_flight/cvn7_observer.py) ·
[Measures](../../reports/cvn7_pose.json). Run the reader with PyMuPDF
(reported VersionBind 2.3) or a compatible build and the pinned PDF. No raw pose tracks
or individual fly identities were available.

| Initial head pose | Trials | Velocity before onset (°/s) | 80 ms (°) | 300 ms (°) | 300 ms after continuing baseline (°) |
|---|---:|---:|---:|---:|---:|
| Pitched up | 21 | 0.34 | 6.79 | 16.66 | 16.56 |
| Pitched down | 11 | 37.02 | 1.02 | −3.63 | −14.74 |

At 300 ms both conventions give opposite signs. A single predicted
integral for both postures has a minimum of 10.15° worst absolute error
on the two displayed means using the raw integrals (rounded to 0.01°).
The 80 ms comparison changes from two positive integrals to opposite
signs after removing pre-onset drift. A signed impulse inferred from
the early graph alone would conflate motion and change in motion.

The figure contains 51 points in each black mean. The maximum discrepancy
from the visible grey averages while every trial is drawn is 0.00305°/s
or less. One downward-start trial stops around 236 ms in the drawing.
Across the final eight points the visible-subset discrepancy reaches
19.59°/s. Restricting the sensitivity check to the ten fully drawn traces
gives −2.79° over 300 ms. This does not repair missing measurements or
estimate uncertainty among animals.

Do not convert the contrast into torque per spike. A staged check needs
the bilateral CvN7 spike trains and onset pose and velocity, and a matched
unstimulated or proprioceptor-silenced trajectory. In the [archived cockpit](NECK_RECRUITMENT.md)
both CvN7 cells were silent. They cannot drive a turn there.
