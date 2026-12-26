# Does the heat signal leave VP2 under an independent point profile?

The [earlier chemistry sensitivity study](../../reports/malecns_sign_diagnostic.json)
specifies 0.275 mV per contact, ACh positive, GABA, glutamate and histamine
negative, no instantaneous aminergic current, and two alternative signs
for unclear cells. Use this existing candidate intact on the same MaleCNS
graph. Its synaptic increment comes from [Shiu's model](../../tools/build_shiu_graph.py).
[Minnick et al.](https://arxiv.org/html/2610.33881v2) also used this
increment, on female BANC with different amine signs, sensory stimulation
and motor interface. Neither study calibrates the male leg or the heater.
The artificial flight profile uses 0.02 mV per contact and treats almost
all ordinary contacts as positive. Its [tonic bound](THERMAL_ACCESS.md)
already excludes all first spikes outside VP2 at that scale even with
every sign made excitatory. A separate small-gain rerun adds no information.

Use one short point-only calculation. No graded APL, local contacts,
spontaneous activity, other modalities, intervention on central cells
or actuator commands. Reuse the historical per-arista stimulus duration
of 70 ms at 25 °C followed by 20 ms either at 25 °C, at 30 °C on both
sides, or at 30 °C on just one side. Omit the artificial knee test pulse.
All four branches fork the same circuit state, including unexpired events.
Do not choose a temperature, sign, interval, count or weight from success.
A second sign run can be omitted if no unclear source emits a spike that
can arrive before the last test tick. In that case earliest-difference
induction makes both outcomes identical on that window.

Expect a warm response on the left VP2_adPN candidate 10736 if the left
volley is excitatory. For its 848 simultaneous contacts, even the response
to that single volley peaks above the 7 mV threshold at this reference
weight. Check the first time against an independent one-neuron calculation
and isolate the left contribution. Observe all other emissions, the two
PPL101 neurons and all source-labeled right knee candidates. A spike in a
relay alone does not establish a command or a learned change. Absence of
downstream activity by 20 ms leaves slower responses unresolved.

[Simulation](../../simplified_flight/signed_heat_pulse.py) ·
[Spike delivery and state](../../simplified_flight/point_frontier.py)

## Observed activity

[Run 51992777962](https://github.com/TryDotAtwo/mukha/actions/runs/51992777962)
used 167,216 objects, 25,587,572 pairs and the archived consensus
transmitter field. The previous package check had compared a source file
to a derived annotation table. Both the correct manifest and the packaged
transmitter file are now checked by the loader. The branches begin at
absolute tick 700. The following counts include the afferents.

| Heated aristae | Total spikes + / − | Active cells beyond VP2 + / − | First 10736 tick + / − | First 11504 tick + / − |
|---|---:|---:|---:|---:|
| Neither | 147 / 18 | 124 / 15 | — / — | — / — |
| Both | 1880 / 104 | 1416 / 89 | 780 / 780 | 870 / 874 |
| Left | 431 / 84 | 338 / 73 | 780 / 780 | 873 / 875 |
| Right | 1626 / 34 | 1235 / 31 | 876 / — | — / — |

Columns pair excitatory and inhibitory assignments to unclear sources,
respectively. Under bilateral heat the first three right afferents fire
at tick 713, all four left at 755. The left volley predicts the observed
first 10736 spike at tick 780 in an isolated scalar calculation.
Under right-only heating, 10736 spikes earlier than its isolated left
input predicts in the positive assignment (876 versus 896). The isolated
explanation cannot account for all arms. The left candidate 11504 fires
only with left heat in this short observation. No recorded spike in the
two γ1 PPL cells or any of the sixteen measured motor candidates under
either assignment. At a fixed delay of 18 ticks, a signal starting at
11504 can only have passed one further chemical edge by tick 899.
Longer effects remain unsettled. Both branches show a sharp dependence
of distributed activity on unknown transmitter assumptions.

### Next discriminant

Use the common event prefix up to the first disagreeing spike. Rebuild
that target's prepare voltage from the recorded event times, impulse
kernel, reset and refractory boundary. Separate contribution by uncertain
presynaptic body. Require both reconstructed voltages to predict the
observed threshold decision without fitting. Inspect type and transmitter
evidence at those sources before assigning physical significance to
the large difference in total activity.

## First threshold affected by transmitter assumptions

[Saved-event analysis](https://github.com/TryDotAtwo/mukha/actions/runs/51993228225)
· [Source](../../simplified_flight/first_chemistry_event.py)
· [Events, branches and first decisions](https://github.com/TryDotAtwo/mukha/releases/tag/thermal-point-20261226)

| Arm | Tick | Source → target | Prepare, + (mV) | Prepare, − (mV) |
|---|---:|---|---:|---:|
| Sham | 852 | 10456 → 10169 | −44.433716 | −48.812527 |
| Both | 776 | 10456 → 10169 | −44.433716 | −48.812527 |
| Right | 776 | 10456 → 10169 | −44.433716 | −48.812527 |
| Left | 829 | 10096 → 18165 | −44.814767 | −45.010309 |
| Left | 829 | 10096 → 520787 | −44.897428 | −45.880571 |

The common prefixes have 11, 15, 11 and 15 spikes, respectively.
Each target straddles the −45 mV threshold. The only differing current
at each such decision comes from one lLN2F_a cell. The source table
gives 10456 an individual GABA prediction and 10096 an unclear one.
Both have unclear consensus and no ground-truth label in that table.
The warm branches share 96 active bodies. Their 1,880 and 104 events
include 1,787 and 86 intrinsic central-brain events. Assigning the full
late difference to one early synapse requires additional interventions.
An independent transmitter observation or a sensitivity analysis across
the whole uncertain class is required. Neither choice can be selected
from the number of spikes on the desired motor.
