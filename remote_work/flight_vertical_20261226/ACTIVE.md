# Does physical pitch vision change spikes against an active background?

A previous signed point test yielded actual motor events. The [mechanical
replay](https://github.com/TryDotAtwo/mukha/actions/runs/51995570330)
fed all recorded schedules to the same [ResidentPilot](../../simplified_flight/resident_pilot.py)
and FlyMimic. The spring reference was zero at both starts. Repeated
schedules were evaluated once, with no neural feedback. Across the 175 ms
available at the vehicle clock, one early 815678 spike moved the control by
up to 0.004016 at −12°. The peak change that the vehicle sampled was
0.002964. Absolute tilt increased by 0.00000798° relative to motor-off.
At +12° the knee moved by 0.00210 rad without making contact. The
later sham spike had only 16.5 ms before the last complete recorded
vehicle step and made no contact by then. The cases do not measure learning.

## Next discriminant

Use the two continuing backgrounds from [TRANSFER](TRANSFER.md) with
each sign assignment. Switch on the first common exposure with a nonzero
registered MaleCNS pitch signal at tick 700. Include the neutral film,
both directions, the original exposure time and all input columns.
Use the previous graded Ort, Tm and T5 pathways from compact_path,
removing each owned point edge. Preserve each other input and arrival.
Test through tick 1780 or the first unequal spike, whichever comes first.
A first disagreement in the neutral arm may reflect changing the synapse
model and cannot establish sensitivity to the picture.

All changed input and graded ownership endpoints are in the re-evaluated
region. Every output to the rest of this point model is an event with
the original transmission delay. Before the first differing event, the
stored external spike lists are the exact incoming boundary. Re-evaluate
every voltage, refractory state, release and delay in the region until
that point. If all events agree, no point-only external observer can have
detected the film over this interval. A voltage change can still matter
with additional graded outputs. There is no animal calibration of receptor
gains or the thermal background here. No policy command or learned state.

## First result at T5

[Two workers](https://github.com/TryDotAtwo/mukha/actions/runs/51995832765)
recomputed 8,220 bodies and 30,425 replacements in each condition.
There are 6,985–19,861 nonzero incoming point slots per thermal history.
Across 12 comparisons the set of changed spikes is empty. The maximum
absolute T5 endpoint change relative to the corresponding neutral
movie ranges from 0.1713 to 0.1726 mV for positive tilt and 0.4541 to
0.4820 mV for negative tilt. For this particular hybrid model ending
graded transfer at T5, all external point events, including motors and
both PPL101, are therefore identical to their respective thermal histories.
This result does not cover any further graded synapse.

## Independent thermal control

On both continued backgrounds test whether direct Kenyon-cell inputs
drive the apparent teaching signal. Remove the outputs to PPL101 of KCg
types, remaining KC types, or both. Keep all other sources, reset and
ordering. Compare also to intact target histories. The historical
profile sets fast output of dopamine cells to zero. Verify this for
both targets before using the recorded intact inputs to predict an
intervention. With induction off and no fast feedback, this is exact
for this point model. It does not predict what a fly would do after
a cell ablation or measure local dopamine.

## Next visual boundary

Use the same two continuing event histories and three scenes. Replace
all T5d → VS, T5c → LPi34 → VS pairs incident on an annotated VS with
the inherited graded operators and no artificial baseline. Use exact
annotations on both sides without outcome-based selection. The earlier
registry still determines which retinal and medulla paths get light.
Track the resulting voltage changes, the first changed spike and all
DNp22 points. This test omits ON, explicit CT1 and electrical coupling.
It can distinguish graded transmission across the last two stages from
loss of that transmission. A voltage contrast on a VS does not by itself
give the fly a motor signal.

## Direct KC inputs in this point model

[Source](../../simplified_flight/thermal_kc_input.py) · [run](https://github.com/TryDotAtwo/mukha/actions/runs/51996268839)

All intact PPL events were reproduced. Each entry counts spikes on
11900 / 11327 through the original absolute end.

| Signs | Drive | Intact | Without KCγ | Without other KC | Without all KC |
| --- | --- | --- | --- | --- | --- |
| + | Sham | 17 / 17 | 7 / 9 | 16 / 16 | 0 / 0 |
| + | Heat | 22 / 22 | 10 / 11 | 21 / 21 | 0 / 0 |
| − | Sham | 7 / 8 | 0 / 0 | 4 / 5 | 0 / 0 |
| − | Heat | 8 / 9 | 0 / 0 | 5 / 7 | 0 / 0 |

Both trajectories depend on direct KC input. The γ-only removal has
different effects between hypotheses. This gives no transfer coefficient
for PPL spikes to extracellular dopamine.

## Graded transmission through VS

[Source](../../simplified_flight/active_vs_transfer.py) · [two workers](https://github.com/TryDotAtwo/mukha/actions/runs/51996392922)
· [all recorded arrays including the stick and KC interventions](https://github.com/TryDotAtwo/mukha/releases/tag/active-transfer-20261226)

4,763 T5d → VS, 6,172 T5c → LPi34 and 476 LPi34 → VS pairs enter
the extension. Monitor 119 LPi34, 18 VS and both DNp22. Three VS
change with the visual stimulus. Across four thermal histories their
maximum positive prepare-voltage changes relative to the corresponding
neutral trace reach 0.00868 mV for positive tilt and 0.05529 mV for
negative tilt. Neither DNp22 has any change in prepare voltage. In
all 12 trials the spike sets remain unchanged. At the nearest approach
DNp22 is still 0.960 mV below the threshold. A transfer result cannot
be inferred merely by comparing these two maxima at different times.

[Suver et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5125229/)
motivate testing electrical transfer between VS and descending neurons.
The chemical reconstruction cannot specify its conductance. Use the
saved histories to bound passive mixing before considering any new
tonic excitation or changed activity model.
