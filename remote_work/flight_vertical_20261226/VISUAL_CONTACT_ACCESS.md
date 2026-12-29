# Can the current local substrate tell the two visual histories apart?

The [previous pulse](FINITE_EXPOSURE.md) changed a sensory spike but
not the local input during the brief induction window. Another necessary
condition for storing a difference between visual experiences is a
different local history at a selected contact. We can ask this question
with the two [archived 350 ms trajectories](AMBIENT_LIVE_RESULT.md).
This requires no new brain simulation.

## Before extracting the comparison

The reconstruction lists 206 KCg-d and 129 KCab-p cells. The molecular
camera in the recent ordinary run addresses 3,012 R1–6 bodies. Use the
actual receptor IDs from both historical runs rather than assuming this
roster. [Vogt et al.](https://elifesciences.org/articles/14009) identify
γd as important for specific visual learning paradigms.
[The adult visual connectivity study](https://doi.org/10.1038/s41467-024-49616-z) describes
the two accessory-calyx streams. Treat the corresponding labels as
anatomical candidates. Neither paper establishes that pitch uses either
stream, that the roles transfer to a particular male or that this is
the complete set of visual KCs.

1. Report every KC subtype separately. Intersect the original γ1
   selection with the pre/post IDs and multiplicities of the pinned graph.
   Count all direct pairs to the two MBONs as well as selected pairs and
   contacts. An unselected projection cannot write this artificial state.
   Count the actual receptor types and the direct photoreceptor inputs to
   aMe12. Include the annotated aMe12 inputs to both candidate populations.
   Separate the present anatomical contacts from the activity measured in
   the two archived histories. No generation of missing connections.
2. Within each subtype and target, compare the set of active sources,
   exact identity-plus-tick histories, count differences and first change.
   Include both signs, all events and both teachers. Neither active count
   nor recording width is chosen from success. Before the local analysis
   confirm that cells from the selected rows correspond to the intended
   identities. Count changes in the two actual motor histories separately.
3. Compute the artificial late mark from the original scalar order at
   every selected pair on those fixed records. Use both observed KC
   histories with each of the two teacher histories in turn, preserving
   the exact teacher body for each group. A nonzero change across KC
   input with both teachers held fixed separately can distinguish local
   input from a teacher-only effect. Report the number of changed pairs
   and the signed and absolute differences at the last tick weighted by
   selected contact multiplicity. Compare with the mean levels. Also
   report a normalized unit test release at that boundary, with the
   same full resource and no new induction, exp(−m). This conditional
   release is an observable of the law, not a spontaneous event.

An identical presynaptic history at fixed teacher gives identical
state by induction. A difference can arise from sensory timing, later
feedback or body movement. Distinguish the time of first divergence
from a statement of its source. The histories have no calibrated
reinforcement or learning. The two records share a simulation protocol
and are not independent animals. Never use the more favourable schedule
as a new teaching signal. If the expected visual sources are absent
or silent, inspect the physical input and the transmission to those
specific cells before testing a new rule for memory.

## Recorded access

[Input and conditional replay tables](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/2dc1a8c7f4fdc31fea01475308b97838d28dff93/flight/visual-access-20261229) were read back at the pinned revision.
Run from the repository root with a staged graph, the sustained archive
and [partition](../../simplified_flight/local_expression.py) in the same
input folder. Only the second command requires the other staged graph
members, chemistry and eye geometry.

```sh
python -m simplified_flight.visual_contact_access resources/graph.zip optic > optic/access.json
python -m simplified_flight.visual_kc_sources resources optic
```

Both old episodes used a molecular eye with 3,012 R1–6 recipients, point
APL, the old six-neuron right tibia driver and no induction. The hot-cell
input was the same in both. They do not use the new passive mount.
The mask covers 23,336 contacts on 1,692 pairs, including 201 KCγ-d
pairs and 32 KCαβ-p pairs. All 129 KCαβ-p were silent. The same 5 of
206 KCγ-d fired, first at 104.9 ms. Different trains in all five,
with three different counts, imply a different local state under the
artificial law if induction had been active.

| MBON11 body | KCγ-d selected pairs | Selected contacts | Contacts changing at fixed teacher | Mean absolute unit probe difference over the two teacher choices |
|---|---:|---:|---:|---:|
| 10704 | 99 | 883 | 36 | 0.00082526 to 0.00083138 |
| 11402 | 102 | 1,030 | 11 | 0.000008398 to 0.000008642 |

The absolute difference is averaged over **all** selected contacts of
that subtype and target, including those with no change. Both PPL101
schedules changed timing despite identical counts of 68 each. Differences
also occur in other subtypes, e.g. 677 and 630 KCγ-m trains on the two
targets. A contact contrast alone is not evidence of acquired control.

The first differing spike of MBON11 (11402) is at 113.9 ms. The first
differing KCγ-d event is at 122.0 ms. Its earliest possible direct
arrival is 123.8 ms, so it cannot explain that earlier MBON11 difference.
The earliest different motor event was at 130.8 ms in 815678. Both
records have three extensor spikes and no firing of the other five
monitored motor candidates.

## Where did those five cells get their drive?

[Full input-row replay](../../simplified_flight/visual_kc_sources.py)
rebound the graded owners, the zero-fast-current policy for uncertain
signs, canonical order, arrival lag, threshold, reset and refractory
loss of arrivals. All 335 targets were pure point recipients. Their
spike histories agree at every tick in both original scenes. Only after
reproducing that result did we change an input class, holding all other
recorded trains fixed. Below, projections are all presynaptic cells
annotated `visual_projection`, including aMe12. The classification does
not establish where any individual spike arose.

| Input to the 206 KCγ-d | −12° spikes | +12° spikes |
|---|---:|---:|
| Full recorded histories | 98 | 95 |
| Remove visual projections | 98 | 95 |
| Only visual projections | 0 | 0 |
| Remove inputs from KCs | 16 | 16 |
| Only inputs from KCs | 515 | 486 |

Total count hides differences. Swapping direct visual projection histories
first changes a KCγ-d spike at 299.1 and 296.0 ms respectively, after the
first differences in both KCγ-d and motor firing. In isolation those
recorded projections produce at most 1.7324 and 1.0449 mV of
depolarization at any of the 206 cells (gap to threshold 7 mV).
KC-only replay removes APL and all other inhibition. This is conditional
attribution to the last input step. Indirect visual input via other KCs
or other interneurons remains possible.

For a separate **all-time** exclusion from rest, let s = 1 + refractory
ticks. A spike resets voltage to rest and clears the trace. When the cell
first becomes ready it integrates zero trace before reading new inputs,
so any two point spikes are separated by at least s ticks. For positive
increments w on one incoming edge the trace is at most w/(1−B^s).
Dropping all inhibition, summing over positive edges and replacing this
trace by its peak at every tick yields

```
V − V_rest ≤ C Σ w / ((1−A)(1−B^s)).
```

This is an outer bound in real arithmetic with the recorded binary64
coefficients and edge increments interpreted as exact rationals.
At s = 23, the multiplier is at most 2.685149. Even unlimited isolated
point firing of aMe12 cannot recruit 151 of the 206 KCγ-d by itself.
For all visual projection inputs together the bound excludes only 19.
The rest are unresolved. These are neither predictions of actual firing
nor bounds on a graded replacement, mixed inputs or a different physiology.

## The missing direct input

No R1–6 connects directly to aMe12. There are 3,065 direct contacts
from R7/R8-like labels, including 1,634 R8p and 48 R8y. None of the
source cells sees light in this configuration. Their contacts are still
owned by the generic point route with the histamine sign. Neither those
sources nor the six aMe12 fire, despite 1,336 actual aMe12→KCγ-d
contacts. [Xiao et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651484/)
found excitatory cholinergic R8 input to the AMA population. The pooled
observation does not calibrate an individual aMe12 conductance or a
fast sign shared across R8 targets.

**Next decision.** The missing coordinates in the graph's own hex fields
do not imply missing optical registration. Join the separate
[author table](../../reports/optic_column_sources.json) to the exact
MaleCNS eye atlas keys, then to the measured lens positions. Count
coverage for all R7/R8 subtypes and direct contacts with aMe12. Check
exposure at the original eye poses before choosing a new transmission
model. A mean of RGB channels is insufficient for this question. Report
the span of central-ray contrast for nonnegative spectral channel weights,
and preserve any ambiguous cases. A central ray is a geometry check.
A finite aperture, spectrum, adapted phototransduction and release law
remain separate physiological questions.
