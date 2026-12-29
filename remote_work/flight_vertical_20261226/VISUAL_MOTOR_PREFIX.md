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
