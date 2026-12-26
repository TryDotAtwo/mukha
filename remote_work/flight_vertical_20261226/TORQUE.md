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
