# Continuous-time conditional cascade

The question is whether opposite changes in the timing of DNp22 (11872)
events reach cell 902476 through the 103-contact pair. This is an isolated
diagnostic using the previous fixed-rate waveform, a shared 200 ms prehistory
and the same imposed backgrounds as [the discrete relay](RELAY.md).

Use the last common spike ordinal counting from the fork for all three arms,
before each of the two horizons (300 and 880 ms after the fork). Report the
fraction with a positive-pitch advance and negative-pitch delay each at
least one native tick (100 µs) in the *same* initial and background phase.
Also report signs without this size requirement and count changes separately.
No common ordinal means no timing result. The threshold of one tick measures
resolution relative to the current simulator and has no physiological status.

The synaptic trace has a 5 ms exponential decay and voltage a 20 ms decay.
The continuous solution between events is bracketed on the rising branch
up to its analytic peak, so threshold crossings between successive arrivals
cannot be hidden by subsequent decay. A spike clears both variables and
arrivals during refractoriness are dropped. The comparison changes both DN
timing and relay integration relative to the discrete calculation. It cannot
isolate the contribution of either change alone.

The workflow reads the timed-relay artifact, or reconstructs the same DN
times from the pinned public recording when run manually with no parent.
Run `python -m simplified_flight.dnovs2_event_cascade`. The array axes of
`cascade/cascade.npz` are initial DN phase, background phase, horizon and
field. The fields are counts for cut, positive and negative, then time
differences from cut in tick units for positive and negative. Phase pairs
are deterministic conditions of the same recorded trajectory.
