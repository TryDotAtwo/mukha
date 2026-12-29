# Earliest motor effect of direct KC to MBON11 depression

## Decision before the calculation

The [recorded visual histories](VISUAL_CONTACT_ACCESS.md) differ at
KCγ-d and in their motor output. A difference alone does not say
whether the direct contacts can express a visual memory soon enough.
Test their entire normalized depression range before considering any
choice of time constants. This is an optimistic opportunity test in
the original untrained, point-APL trajectories. An opportunity does
not imply that an observed spike, movement or decision came from a
particular path.

Use the first differing body-and-tick event in the six motor neurons
actually read by these trials as the deadline. Report both poses
and both MBON11 bodies. Compare all selected contacts, each annotated
KC subtype separately, and the union of the two visual candidates
KCγ-d and KCαβ-p. Determine the earliest change for the following
two questions.

1. Allow arbitrary transmission of the selected part of every event
   in the designated group from the first tick, including pre-existing
   differences in memory.
2. Keep unit transmission until the first difference in spike trains
   within the designated group of selected presynaptic cells.
   Then allow arbitrary transmission, even simultaneously on all these
   contacts. This isolates the time available for expression after
   a difference in the presynaptic history, without requiring that
   difference to be visual or that any release rule could exploit it.

Vary each emission between zero and full normalized release on the
selected contacts, preserve the ordinary residual, and keep all other
contacts at their original strengths. Replay the shared prefix in
ascending CSR order with the actual delay, trace, threshold, reset and
refractory handling. For a point target until the first changed spike,
both positive filters preserve the order of their inputs. Therefore
the two extremal envelopes detect the earliest possible change.
Check the original MBON11 trains exactly. This argument ends at the
first differing spike **across both targets**.

To turn this into a lower bound at the body, use the minimum number
of edges from either output to any motor reader in the original
anatomy, even allowing zero-current connections. Every chemical path
in this configuration has at least the queue delay per edge. Omit all
further integration and body delays to favour early transmission.
Since the only changed outputs are point spikes, the outside world
cannot differ before a motor command differs. An earliest arrival
later than the deadline excludes this restricted route. Otherwise the
test is inconclusive. The test concerns direct changes to these
contacts with a common initial neural, eye and body state. It cannot
exclude other plasticity, earlier feedback from an already changed
state or subsequent decisions.

## Shared-prefix result

The deadline is tick 1308, body 815678. The two first-difference
histories here start from rest, last 3,500 ticks at 0.1 ms and have
unit release. These six readers match the original experiment. The
shortest anatomical route from each output to any reader has three
edges, hence at least 54 ticks. The following are earliest MBON11
differences. A dash means both trains were preserved for the full window.

| Allowed changes | −12° | +12° |
|---|---:|---:|
| KCγ-d and KCαβ-p from entry | 1129 | 2262 |
| Same 233 sources from first group difference at 1220 | — | 2262 |
| All 1,692 sources from entry | 1064 | 1064 |
| Same 1,692 from first group difference at 1059 | 1098 | 1098 |

Only five cells of the visual group emit in either case. Even changing
all 233 selected transmissions after their first presynaptic difference
cannot explain the first motor difference at either pose. For +12°
the conclusion holds even from entry. For −12° an earlier stored change
remains unresolved. The same method cannot exclude effects from the
whole γ1 partition.

## Can an earlier change travel through the rest of the network?

At −12° KCγ-d body 117936 fired at tick 1049. Before the first spike
of MBON11 body 10704 at 1129, this was the only active changeable input
in the visual group. It covers 14 of 17 contacts. A change in output
timing could arrive at another target before 1308. Check whether
an altered motor train is possible before investing in longer episodes.

Bound the actual recurrent pathways within this prefix. Starting from
the active selected rows, propagate possible spike differences forward
through the original directed edges, allowing every sign-consistent
combination of uncertain arrivals. Retain the actual threshold rule,
reset and the possibility of a missed arrival during refractoriness.
A delivery can affect a point threshold only on a later tick. Allow
graded and external cells to change from the first possibly altered
delivery to them. Treat them conservatively as possible sources at
every subsequent tick. Focus on cells with enough time to reach any
of the six readers. If the outer set still reaches a reader, the bound
is inconclusive. Otherwise no such release rule could change the first
motor event with these initial conditions. This proof would concern
the original molecular-eye and point-APL runtime only.

## Tightening the recurrent bound

The coarse relaxation reached 52 unresolved motor slots, all in
810098. It treats independent times as separately optional. A shift
of one MBON spike by one tick thus also permits both or neither
event, a loss of information that can grow through recurrent paths.
The 52 slots are not predicted firing, and early termination prevents
any inference about the other readers from that attempt.

Instead split the history at possible MBON spike times. Each block
is exactly one delay long, or the final remainder. No event in that
block can influence the next spike in the same block, and at most
one spike per cell fits in it. Bound each output from its last
reset using its own possible release intervals. On a no-spike
branch cap voltage at the threshold. Keep the original correlations
of all output events in the recurrent point circuit, and use only
cells that can still reach a reader by the deadline. Check the
unaltered histories of affected point rows and the survival of the
complete unaltered branch. Stop a branch before an unsupported
change to a graded or external channel. A retained branch can still
be an overapproximation of the continuous state of the writer.
