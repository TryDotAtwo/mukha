# Which thermal inputs can reach a front flexor?

The [original gain statement](../../simplified_flight/thermosensory_probe.md)
uses 0.02 mV per contact, as does the isolated [historical chain](../../simplified_flight/thermal_escape_replay.py).
The signed point layout in the current [motor records](AMBIENT_LIVE_RESULT.md)
uses [0.275 mV per positive contact](../../reports/malecns_sign_diagnostic.json).
A bound on the former says little about the latter. Resolve the difference
on the cited path before changing the thermal receptor model.

Use the complete retained body rows, all seven VP2 afferents and the
previously named sequence 10736 → 11504 → 11455 → 10360 → 800539 → 810098.
Test both actual fast signs and the more permissive positive magnitude
on that sequence. Keep the graph intact. The question concerns a path
isolated from other excitation. A negative result cannot rule out
support from other paths or from coincident input.

## Before computing the comparison

First give each source its own unlimited train with the minimum allowed
gap and allow any relative phase. This upper limit can exclude single
links even without knowing the arista spike schedule. Then carry the
implied minimum interval through relays, because a reset and a bound
on the input limit the fastest subsequent spike. Record the first
unsupported edge with and without that restriction. Test in real
arithmetic under the recorded point recurrence. The sinusoidal or
graded transfer to unrelated visual neurons has no role in this bound.

Separately reuse both 350 ms untrained histories and actual emission
times. Reconstruct the ordinary rows from all their incoming events
before interpreting any cut. For each target of the named route,
separate arrivals from its identified predecessor(s) from the rest,
preserving multiplicities, refractory drops, original event order
and delay. Compare every recorded spike of these targets with the
reconstruction. Suppress only the predecessor input at one target at
a time while keeping other trains frozen, and also drive that target
only from its predecessor. For a silent cell, report the membrane peak
as well. No delay or gain can be chosen from the direction of a motor
response. A cut effect on the recorded boundary does not demonstrate
a complete feedforward chain, a closed-loop intervention or learning.

The extra left object 360278126 carries the annotation “outlier from
other TRN_VP2.” in the pinned node table. Retain it. The separate adult
[FAFB anatomy in Marin et al., Fig. 1F](https://pmc.ncbi.nlm.nih.gov/articles/PMC7443704/)
also has three VP2 afferents on the right and four on the left.
Neither the count nor the label supplies that object's firing rate.
