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
