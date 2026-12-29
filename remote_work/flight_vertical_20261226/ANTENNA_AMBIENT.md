# Where does the no-heat burst start?

[Preceding question](KC_LATERAL.md) · [Code](../../simplified_flight/antenna_ambient.py) ·
[All groups and trains](../../reports/antenna_ambient.json)

The 135 ms [point](GAMMA_SESSION.md) and [spatial](RETINAL_SLOPE.md)
recordings use the same 25 °C tonic arista hypothesis from rest. There
is no warming command. The stimulus gives each of the three right VP2
objects 37/3 Hz in isolation, and each of the four left VP2 objects
37/4 Hz. The measurement behind 37 Hz was an extracellular recording
in an Ir93a-null preparation. The allocation, synchrony and conversion
to a voltage increment are hypotheses. [Source and limitations](../../simplified_flight/thermosensory_probe.md).

## Conditional result

The circuit contains 7,942 bodies selected by anatomical annotations,
1,364,594 incoming pairs (1,157,054 internal) and 6,046,717 incoming
contacts. No selection used observed spikes. Outside point trains are
the recorded emissions or silence. The ordinary APL or both spatial
arbors retain the inputs and outputs appropriate to each condition.
No internal spike is prescribed. Both intact replays agree with every
spike ID and tick (8,088 point and 19,056 spatial), and all 5,400
teacher voltages. Graded APL has no point emissions.

| APL | Physical VP2 increment | Outside trains | ALPN spikes | KCγ spikes | PPL101 per cell |
|---|---|---|---:|---:|---:|
| point | on | recorded | 2162 | 2230 | 8 |
| point | off | recorded | 11 | 1 | 0 |
| point | on | silent | 2491 | 3970 | 9 |
| spatial | on | recorded | 2221 | 6307 | 11 |
| spatial | off | recorded | 13 | 5 | 0 |
| spatial | on | silent | 2536 | 6730 | 11 |

VP2 alone suffices for early PPL spikes on these anatomical rows.
The intact exterior alone, even with the recorded response to VP2,
does not. Removing the stimulus first drops three simultaneous right
VP2 spikes at tick 789. Without the exterior, the first difference
is an added spike of 18959 at tick 878. For example, the first point
γ spike occurs at tick 996 in either case, but the first cell changes
from 58013 to 87660. This reinforces the need to compare the identities.

These interventions hold the rest of the animal fixed or silent.
They do not establish the same response after a closed-loop
whole-animal intervention or a property of real thermoreceptors.
With neither drive nor boundary input, rest and empty queues give
zero spikes by direct induction on these equations.

Run `python -m simplified_flight.antenna_ambient stash graph.zip apl.npz`
with the [three episode archives](../../tools/publish/local_session_20261229.json),
[graph release](https://github.com/TryDotAtwo/mukha/releases/tag/data-2026-09-27)
and joint projection.

## Which aspect of the drive is necessary?

In each intact history there are 14 right and 13 left VP2 spikes.
The first right triple occurs at 78.9 ms. Before changing any model,
separate initiation from amplification by returning signals on VP2.
Keep the recorded exterior and the same tonic increment but suppress
all synaptic current onto the seven VP2 **somatic point equations**.
This tests isolation, without implementing actual terminal modulation.
A decrease in VP2 spikes without loss of downstream PPL recruitment
would exclude afferent re-excitation as the sole source. Then, with a
silent exterior, transmit only the first naturally generated simultaneous
wave from the isolated afferents. This is a sufficiency test for that
wave on the restricted anatomy, with neither later VP2 arrivals nor
induced external feedback. Use the same APL cases and stop time.
For each afferent and its unaltered contact counts, also bound the
largest ordinary postsynaptic response to just one spike from rest,
before a threshold reset. This distinguishes a single-input threshold
from dependence on exact synchrony at the first relay. It does not
measure the unitary response in vivo.
