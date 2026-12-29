# Local effect of exchanging the available heat schedules

Both [physical exchanges](HEAT_ACCESS.md) predate molecular vision. Each
has two 270 ms heater commands, ordered differently on the same
recipient. They were found by an interval analysis. They establish no
robust angle setting. This question uses the two observed schedules
without selecting a threshold or changing the actuator.

Apply the [gamma1 diagnostic](LOCAL_EXPRESSION.md) to each case. The
exchange arrays start at 70 ms. Require exact agreement of the entire
warm overlap up to the first command difference before using the
earlier warm prehistory. Require static target spikes to match the
archive for every arm. Check all earlier inputs and both sides. Keep
the depletion control to distinguish resource effects.

For each recipient and each of its two recordings, hold every point
input fixed, including KC timing, unselected contacts and direct
PPL inputs. Exchange **only** the teacher events used by the local rule
with those from the other schedule on that same recipient. A teacher
contrast must first change a release, survive the delay and change
a target spike to be visible as point output. Compare the first change
to the actual motor timing. Compute teacher counts and finite-window
drive area separately. Equal heater duration does not imply equal
modulatory exposure. Preserve both absolute and signed information
through the terminal marks and spike trains.

This buys a discrimination that a longer run of the decaying profile
cannot give. If output never changes, do not use the heater difference
as evidence for this mechanism. A changed spike can justify checking
transfer downstream. Frozen inputs thereafter cannot establish the
direction of closed-loop learning. The ten-second limit of this
profile still applies.

## Results on recorded inputs

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52442192678) · [Spikes, drive and readouts](../../reports/gamma1_exchange.json) ·
[Source](../../simplified_flight/local_exchange.py)

The initial attempt stopped before replay. In the [original session](https://github.com/TryDotAtwo/mukha/blob/ab526d300f2a52d41f691a6f1106ca66a4356924/simplified_flight/live_signed_point.py)
the refractory exception for 12569 was part of the circuit identity.
Neither MBON11 is that body. This identity matched. There were zero
events before tick 700. The complete overlaps matched through tick 2299
with 43,936 events for negative pitch and 43,935 for positive pitch.
All eight static target spike trains matched.

Times are absolute ticks of 0.1 ms. The last two columns show the
first changed output spike from exchanging only local teacher events
on each of the two sets of incoming point events.

| Pose | Target | PPL | Counts | First selected KC | First recorded target | First PPL | On contingent inputs | On yoked inputs |
|---|---|---|---|---:|---:|---:|---:|---:|
| −12° | 10704 | 11900 | 48 / 47 | 2367 | 2496 | 2510 | 2947 | none |
| −12° | 11402 | 11327 | 49 / 49 | 2410 | 2453 | 2509 | 3404 | 2912 |
| +12° | 10704 | 11900 | 50 / 48 | 2408 | 2491 | 2590 | none | none |
| +12° | 11402 | 11327 | 50 / 50 | 2428 | 2556 | 2541 | 3102 | 3035 |

At 11402 both swaps preserve teacher count. For the negative pose
the swaps change timing without changing output counts in either arm.
For positive pitch the counts change from 42 to 43 and from 42 to 41.
In all eight cases the weighted sum of absolute release changes from
exchanging teachers is positive and below 0.18% of the corresponding
sum for turning induction on. These are within-record magnitudes.
Exposure here is the integral of artificial c up to 350 ms. Equal
heater duration and even equal PPL counts leave this integral different.

### Timing exclusion

At positive pitch the motor event at 2528 precedes both PPL differences.
For negative pitch the earliest target change due to exchanging teacher
events across either frozen arm was at 2912, 55 ticks before the first
motor difference at 2967. Neither target is a graded source or target.
The [incoming rows](../../simplified_flight/learning_evidence.md) of the
six observed motors and their 622 predecessors exclude one-edge and
two-edge routes. Each chemical edge takes at least 19 ticks to another
cell's first changed source sample or threshold decision. Point input
arrives after 18 ticks and first affects voltage on the next tick.
A [graded delivery](../../simplified_flight/lamina_ort.py) also waits
18 ticks and follows all source samples and thresholds. Even three
fastest edges therefore take 57 ticks. A change at 2912 could first
affect a decoded motor spike at 2969 or later.

The isolated teacher timing effect here is too late to explain either
first motor difference. The archives had induction off. This conditional
calculation does not establish the trajectory under closed-loop induction.
Do not tune gamma1 parameters or a heater threshold using these outcomes.
