# Which front-leg muscles receive archived motor events?

Before reading the additional units, use all front-leg rows from the
[motor annotation join](../../reports/curated_motor_targets.csv) and both
[continuous histories](AMBIENT_LIVE_RESULT.md). The goal is to determine
whether restricting the earlier interface to the tibia hid an active
antagonistic motion. This choice preserves the observed spike trains and
avoids changing sensory inputs. It cannot resolve how changed pose would
affect neural activity. If there is no antagonistic command even with the
additional channels, check afferents and premotor drive before a new
long neural trial.

## Projections

1. The bilateral primary tibial pools provide the common reference under
   the [mirrored leg hypothesis](MIRRORED_FORELEG.md).
2. Group uses a unique named tendon in the XML and agreement between
   curated group and source label. Multiple motor units can share a tendon.
3. Label includes the same unique targets with source names alone where
   no curated group exists. We report the full inventory even for groups
   with ambiguous or absent muscle counterparts. A single combined
   promotor label cannot allocate drive among three different tendons.

The [projection](../../simplified_flight/foreleg_readout.py) expands
abbreviations in the original annotations, including the spelling
"accesory" in the XML. Somatic side is a conditional effector-side
assumption across all three projections. Neither the annotation nor
this test measures axon laterality, motor unit class or twitch force.
The opt-in pilot retains one saturating increment per individual event
using the existing engineering constants. Those constants remain
unvalidated against muscle force recordings.

## Physical question

Replay each distinct active projection once through the ordinary pilot
interface, the mirrored cockpit and the pitch bench. A change must reach
the **applied** pitch at the vehicle boundary to count mechanically.
Report the signed range relative to the previous same-pose silent trial
and the bilateral tibia trial, plus absolute-error changes at the end
and on average. The sampled throttle is an observation only on the
fixed-thrust bench. At the first available vehicle boundary with a
proximal twitch check that a restored decoder and body produce the same
remaining samples. No flight, learning, firing-rate fit or biological
acceptance follows from replay.

## Census result and independent nerve check

[Original census](https://github.com/TryDotAtwo/mukha/actions/runs/52426470790)
on the frozen histories (induction off). Counts are cells or emitted spikes
in the model, not independent animals.

| Pose | Active / total | All spikes | Tibial | Group | Label | Group final error Δ |
|---|---:|---:|---:|---:|---:|---:|
| +12° | 20 / 135 | 147 | 12 | 33 | 33 | −0.116877° |
| −12° | 18 / 135 | 138 | 10 | 35 | 36 | −0.190334° |

The group drive restored the remaining measured traces byte for byte
from tick 1200 at both poses. Relative to the silent mechanical control,
the tibial command at +12° reached +0.965443. Additional named muscles
changed the peak direction to −0.415374. Sampled throttle was already
at its limit throughout each pose. Fixed pivot thrust does not depend on it.

**This result motivated a post hoc test.** In the [anatomical appendix,
Table A4](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=11)
and [Fig. A6](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=23),
the intra-coxal trochanter extensor uses ProLN. Two active cells 803412
and 838321 carry that muscle label but exit via ProAN in the
[MaleCNS table](../../reports/curated_motor_targets.csv).
Restrict the group hypothesis to the exit nerves in the anatomical
appendix. Preserve the group observation and original spike journals.
Do not reassign conflicts to an antagonist. The source is another animal
and the test does not prove homology. The [two pleural remotor/abductor
axons](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=19)
use ProAN. The [tibia extensors](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=31)
use ProLN. Individual cross-dataset matches and force calibration remain open.

The [DProN promotor group](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=15)
has unresolved per-unit targets. It emitted 73 and 61 events respectively.
It stays unprojected. The main trochanter flexor has distinct fibre
populations and a common tendon ([A8](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=26)).
An assignment to the two XML channels does not follow. The
[FlyMimic model](https://arxiv.org/html/2509.06426v1#S3.SS2) represents a fast
tibia flexor. The tibia-only pooling of all five primary flexors is
conditional even though these units are silent here.

## Distinguish a schedule effect from passive changes

At each starting pose replay both complete schedules under the
nerve-constrained projection. Use the previously measured silent
control at that pose. To measure whether the pleural remotor/abductor
class is required, disconnect its output bilaterally, keeping every
other tick, activation law, and anatomical assignment. Reuse the prior
tibia trial where the active schedule is identical. A supporting
schedule effect requires the two schedules to drive opposite applied
changes at a common pose. Require lower mean and final absolute error
than silent at both matched poses. Report the final absolute angle as
well, since counteracting drift need not reduce error from the initial
pose. The cut addresses the whole class, not a unilateral axon by itself.
Any surviving explanation still requires an actual closed loop and a
test of learning.

## The two-way result did not survive the nerve check

[Run 52427507988](https://github.com/TryDotAtwo/mukha/actions/runs/52427507988) ·
[replay source](../../simplified_flight/foreleg_nerve.py) ·
[plot, input event times and measurements](https://github.com/TryDotAtwo/mukha/releases/tag/pitch-foreleg-20261229)

The two conflicts removed were 803412 and 838321. They contributed 18
of 33 and 20 of 35 projected events in the positive and negative histories
respectively. Every remaining schedule increased applied pitch relative
to silent. Error changes below are in degrees relative to the silent
same-pose arm. The last column is the actual signed pitch.

| Pose | Recorded at | Peak command Δ | Mean error Δ | Final error Δ | Final pitch |
|---|---|---:|---:|---:|---:|
| 12° | +12° | 0.965443 | 0.032964 | 0.226283 | 12.303978° |
| 12° | −12° | 0.958980 | 0.085836 | 0.398993 | 12.476688° |
| -12° | +12° | 0.401602 | -0.010869 | -0.083299 | -11.944092° |
| -12° | −12° | 0.432528 | -0.035709 | -0.190334 | -11.837057° |

The right remotor event in the positive history occurred at tick 3007
(body 803314). Cutting both sides of the class leaves the final errors
unchanged at the displayed precision. This does not exclude interactions
with the excluded units. Holding neural activity fixed excludes reafference.
The incoming patterns were recorded in a different leg configuration.
Neither mapping is an independently calibrated spike-to-force law.

The next useful motor input is a matched single-unit force transient
with the simultaneously recorded spike, known side, initial joint pose,
mechanical load and instrument response. A single peak alone cannot
identify an excitation waveform and a force scale. Preserve uncertainty
in the alternative anatomical interpretations until individual axons are
identified. Separately resolve why the passive throttle is already on a
stop before using it in a full mission.

## Transfer is only partially identified

[Candidate implementation](../../simplified_flight/motor_transfer.md) ·
[Independent input and cost selection](../../simplified_flight/motor_study.py) ·
[Observed histories and algebraic result](../../reports/foreleg_identification.json) ·
[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52432425956)

The nerve constraint assigns 15 of 138 and 15 of 147 events. The right
tibial extensor candidate 815678 is the only assigned right unit present
in both histories. Its [fast or slow identity remains unresolved](../../reports/published_fanc_manc_ti_extensor_audit.json).
There is no paired biological measurement or priced cohort in these
histories. The program recommends no purchased screen. The earlier
fixed twitch is an archived diagnostic.

The two triples are (1308, 1539, 3319) and (1902, 2553, 2827).
For any fixed positive gain g ≤ 1 in the first-order saturating model,
the sign of the difference in integrated normalized excitation, plus
minus minus, reverses once with survival. Divide out the common factor
g² d^231 / (1−d). With q = 1−g, the remaining polynomial is

    1 − d^43 − d^420 − q d^694 + d^1549 + q d^1780.

All crossover times lie between 21.53246 and 23.56186 ms. Faster
decays favor plus, slower decays favor minus. This uses the silent
continuation through the entire tail. At the original finite endpoint
T the correction to each integral is −d u(T)/(1−d). Compare those
terms if measuring only inside the recording. This result precedes
the actuator floor, force-length dependence and contact.

Under equal absolute readout errors a measurement of isolated excitation
at tick 225 (22.5 ms) after a measured initial amplitude gives the
largest separation of these boundary ratios, 0.35172 vs 0.38484.
This describes which observation could resolve a sign, subject to an
independently identified right T1 unit, known timing, load and observer.
The recorded peak alone is insufficient. Biological uncertainty remains.

## Excitation actually observed through tick 3499

[The finite-window calculation](../../reports/foreleg_window.json) uses the
same histories and the two matched 350 ms endpoints from the
[sustained replay](../../reports/afferent_access.json). For each positive
event gain the crossover exists and is unique in this conditional law.
It falls between **87.04057 and 101.90543 ms**. The fastest boundary
occurs at an interior gain. Sampling only gains near zero and one would
miss it.

For every time constant strictly between 23.56186 ms and 87.04057 ms,
the two readouts have opposite signs at every positive gain. The
minus record ends only 181 ticks after its last pulse. Much more of
that pulse remains outside the recorded sum. The optional single
normalized sample for the finite-window question moves to 94.1 ms
under the same error and cost assumptions (0.33922 vs 0.39716).
The crossing estimates are conditional on fixed discharge times and
zero starting excitation. They supply no physiological time constant for
this cell. Neither a force ordering nor a change of policy follows.
[Run with the recorded endpoint](https://github.com/TryDotAtwo/mukha/actions/runs/52437952106).
