# Continued vision reaches the right extensor on both sides of level

The imposed retinal withdrawal at 40 ms was unnecessary for early recruitment
in these two histories. The first point events were in Pm4 before the first
VP2 spike. The 25 °C VP2 input was present throughout. Both histories contain
three spikes in right tibial extensor 815678 and zero in the other five
modeled pitch motor cells. The pitch command changed in both poses.
The absolute pitch error increased at negative pitch and fell slightly at
positive pitch, relative to the corresponding motor-off trajectories.

[Question and scope](AMBIENT_LIVE.md) · [Executed code](https://github.com/TryDotAtwo/mukha/blob/41ab7d288b2858091ffcb99201b36f04d1b501ca/simplified_flight/ambient_live.py) · [Jobs](https://github.com/TryDotAtwo/mukha/actions/runs/52408988792) · [Data](https://github.com/TryDotAtwo/mukha/releases/tag/visual-sustained-20261229) · [Plot](https://github.com/TryDotAtwo/mukha/releases/download/visual-sustained-20261229/visual.png)

| Measurement | −12° | +12° |
|---|---:|---:|
| First Pm4, ms | 62.9 | 62.8 |
| First VP2, ms | 78.9 | 78.9 |
| First descending neuron, DNp07, ms | 80.3 | 80.2 |
| Extensor spikes, ms | 130.8, 153.9, 331.9 | 190.2, 255.3, 282.7 |
| Total point events | 122485 | 120760 |
| Absorbed photons | 423762 | 425907 |
| Peak absolute applied command difference | 0.0266783 | 0.00721214 |
| Mean absolute error change, degrees | +0.00129222 | −0.00000274 |
| Final absolute error change, degrees | +0.00821337 | −0.00007166 |
| Final pitch, degrees | −12.00804079 | +11.99992834 |
| Loop wall time, s | 413.56 | 399.46 |

Each simulation covers 3500 ticks of 0.1 ms on the published graph with
766586 graded replacements, continuous stochastic phototransduction and
passive physical contact. The compiled receptor matched the single-cell
reference over 423 ticks across restoration. Each 400-tick prefix matched
the earlier photon counts and monitored retinal and visual voltages. All
later inputs came from the live view. See the [withdrawal comparison](RECTIFICATION_RESULT.md).
An earlier spike in one population does not determine its full causal chain.

Each directory in the [manifest](sustained_manifest.json) contains live.json
and live.npz. Events record tick and body ID. Posture records body tick,
extensor and flexor activation, opening, front and rear contact forces,
stick angle and pitch command. Vehicle records plant tick, applied pitch
command, pitch angle and angular velocity. The clocks differ. Angles in the
arrays are radians. The [plot script](plot_sustained.py) subtracts the
archived same-pose motor-off records on identical vehicle ticks.

Induction and spatial APL were off. No learned correction, biological
validation or flight is established. Swapping the two measured motor
schedules at each fixed pose can separate the influence of their different
timing from the mechanics of the two initial poses without another neural run.
