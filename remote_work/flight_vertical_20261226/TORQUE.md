# Yaw preference after heat is switched off

The first flight milestone requires a second unreinforced response after
10 s. The [existing protocol](../../simplified_flight/thermosensory_probe.md)
selects 10–40 s after the last training period as the first comparable
window for yaw in tethered flies. This checks an observable and its timing.
It cannot calibrate a cell-level decay constant, a temperature at a sensory
organ, a learning site, performance at a lever, or simulated retention.

Use [Ehweiner et al., Table 3 and Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC11109550/),
[the stated file roster](https://epub.uni-regensburg.de/54804/1/torquetest_twogroups.yml)
in [the author dataset](https://doi.org/10.5283/epub.54804), and the raw XML
with the same filename beneath the same deposit. Respect the YAML groups,
including the exclusions already made by the authors. If source linkage
fails, keep the journal comparison open. The pinned
[author software example](https://github.com/brembslab/DTSevaluations/tree/19d1393ca4140143c84e93a58cfc09d57b6fa571/example_data/Self-learning)
has a separate WTBerlin control group. Only when the target archive fails,
use that example, explicitly identified, to assess the reader and make a
separate descriptive measurement if its protocol matches. No pooling or
replacement based on a matching basename.

Select the declared sequence of yaw periods by their XML labels and heat
contingencies. For each fly take [10,40) s relative to the beginning of
each of the two pretests, the intermediate test and the first test after
final training. The primary contrast is the last of these minus the second
pretest. Check pre-existing drift with the second versus first pretest.
Report the difference of these changes too. The latter only adjusts for
equal change between windows, not arbitrary time-dependent bias. This
experiment has no matched yoked comparison in these two arms.

The [time-series specification](https://github.com/brembslab/DTSdatamodel/blob/19487015e9265325d27064049719ddb93f1142f1/markdown/DrosophilaTimeSeriesDataModel.md)
sets positive torque to right, negative to left. Compute (unpunished
seconds − punished seconds)/30 using exact overlap of each time interval
with the requested window and left-held signed torque. Treat zero and
unobserved time as undecided. Their combined duration bounds the change
if all ties were sent to either side. Use the first timestamp in the
period as origin, and separately the cumulative scheduled start from
the first sample. Record maximum sample gaps. Keep the two sides separate,
then average their means equally to cancel a common handedness shift.
Only flies count toward n and the standard error. Do not infer laser
power from a protocol flag. Compound the conclusion only if the direction
agrees between assignments, clocks and tie bounds. Otherwise report the
disagreement. No gain or threshold in the flight simulator depends on
the numerical result.

## Observed time courses in 43 author-selected wild-type flies

[Reader](../../simplified_flight/torque_retention.py) ·
[Run 51989710766](https://github.com/TryDotAtwo/mukha/actions/runs/51989710766) ·
[Machine summary](torque_summary.json)

The publication's YAML linked 22 left-punished and 21 right-punished
records. All 43 XML files were accessible, distinct by content, and
agreed with their roster side. No example data were used. The index is
on [−1,1], with positive numbers favoring the unpunished side.

| Punished side | First baseline | Second baseline | Intermediate | Post | Post − second (SE) | Prior drift | Difference of changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Left | −0.0055 | 0.1603 | 0.1599 | 0.2355 | 0.0752 (0.1871) | 0.1658 | −0.0906 |
| Right | −0.1534 | −0.1567 | 0.5796 | 0.6240 | 0.7807 (0.2267) | −0.0033 | 0.7839 |
| Balanced | −0.0795 | 0.0018 | 0.3698 | 0.4297 | 0.4279 | 0.0813 | 0.3466 |

The within-fly change was positive for 13 of 22 and 16 of 21 flies.
Equal weighting of the assigned sides gives a change of 0.427916 using
recorded phase starts and 0.427680 using the nominal schedule. The
ambiguity from zero or unobserved time is at most 0.002110 on the
balanced contrast. This is distinct from sampling uncertainty. Signs
for the simple change agree. The prior-drift comparison differs by side
and the left estimate is small compared to its sampling error.

The observations constrain retained yaw behavior for this task. They
do not identify a general bilateral motor gain, a local retention time
constant, or a foot-lever response. There is no matched movement-only or
yoked heat control in this comparison. The 30 s window is not a
measurement at one time point. Using either group's number to tune
the pitch motor circuit would conflate the behaviors.
