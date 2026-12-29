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
