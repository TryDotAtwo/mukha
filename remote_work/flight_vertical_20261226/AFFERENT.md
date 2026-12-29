# First-spike accessibility from the leg

The published voltage histories do not supply a current per degree.
Before choosing a gain, ask whether even idealized emission timing could
recruit a silent flexor. Use both 350 ms sustained exposures, actual signed
point weights, the same nerve and motor census, and no new induction.
Check the recorded pre-threshold voltage wherever archived. Any mismatch
invalidates that reconstruction.

Compare the existing single right knee candidate with the union of the
four previously screened right ProLN classes SNpp39/41/50/51. Allow
arbitrary point spikes at the native minimum separation. For each
threshold tick choose the more favorable of including the oldest available
impulse and skipping it. Distinct ticks can have distinct maximizers.
At the motor cell this bounds all schedules through the direct links.
For one intermediate cell, rule out silent relays whose first spike
cannot occur even under this relaxation. For other relays allow all
schedules beginning at the earliest unexcluded tick, or tick zero for
already active or externally driven relays. Variable inhibition may vanish.
Keep all remaining recorded inputs unchanged. This is a feedforward
counterfactual under fixed background. Neither reachable upper values
nor anatomical contacts demonstrate a measured response.

The decision threshold is the actual point threshold. If even the upper
bound does not cross it, a gain adjustment in that route cannot explain
recruitment in this conditional model. If it crosses, retain the uncertainty
and prioritize anatomy or physiological evidence for the surviving routes.

## Result and remaining comparison

[The recorded rows](../../reports/afferent_access.json) and
[first calculation](https://github.com/TryDotAtwo/mukha/actions/runs/52432999689)
leave all five main and nine accessory flexors silent in each original
history. With only 913052 variable, even allowing an intermediate relay
gives a maximum of −49.626 mV in the main pool, below −45 mV. All eight
candidate afferents together still fail via direct routes. The largest
accessory bound is −45.472 mV. Across both histories the two-link
relaxation leaves 810098, 1050091581 and 1050126678 unresolved.

For those rows only, tighten the interval between successive relay
emissions. A reset at s clears both voltage and synaptic state. The first
usable incoming pulse at s + R affects voltage one tick later. Maximize
over arbitrary sensory trains in the available recharge interval, adding
the exact signed fixed arrivals. For an emission at t find the latest
previously possible reset s leaving enough voltage. Allow any earlier
eligible predecessor, even when the signed dynamics might exclude it.
A second interval optimization bounds delivery to the motor cell.
Require recorded relay events to remain admissible. A tighter upper
bound below threshold excludes that route in this fixed-background
two-link assay. A crossing still requires a realizable schedule.

## Including the reset

[Results](../../reports/afferent_recovery.json) ·
[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52433433562)

With recovery, 810098 remains at or below −49.0285 mV and 1050126678
at or below −47.9662 mV. This excludes all five main flexors in both
presentations even in the two-link relaxation. The remaining accessory
candidate 1050091581 reaches an upper estimate of −41.4326 mV. An
important positive relay is IN21A022 (904286). Neither the number nor
the timing of its actual spikes follows from this optimization.

Use a single constructive control, all sources forced at their first
possible emission tick 1 and thereafter at the fastest reset-allowed
interval. Recompute all retained excitatory and inhibitory relays from
the same train and every fixed arrival in published order. Verify the
unmodified input reproduces recorded relay and recipient events first.
Keep other inputs, including longer feedback routes, on their original
schedules. A positive result establishes possibility for this restricted
network only. Failure on this one control would leave other schedules open.

Also remove each positive delivery in the upper bound and find the
necessary per-source spacing by monotone bisection, without retuning
any parameters. Increasing a common minimum spacing shrinks the
admissible set. It cannot increase the independently maximized drive.
This is a necessary bound on at least one interspike interval. It
cannot be converted into a measured mean firing rate.
