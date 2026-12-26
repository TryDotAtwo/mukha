# Can a single VS stream carry the direction?

Keep the previous 333-tick conditional baseline, k=0.5 and the native
discrete DN model. Subtract only the existing point rest potential from
each recorded VS 10112 stream. Start from the same 333 phases **before**
the 120 ms common prefix. Do not reset at motion onset or subtract the
stationary recording. Use the last completed sample at 1 ms spacing.

Score against the separately simulated stationary run under the same
intervention. Compare the first differing event (positive earlier,
negative later) during motion and across the complete post-fork recording.
Can either train be exactly reproduced by the opposite sign at *any*
sampled phase? Compare three representations separately. The order for
unique counts is zero, positive and negative. For opposite-direction
ambiguities the order is positive, negative.

* Number of events
* Number and ordered interspike intervals, ignoring first-event time
* Full tick sequence in the known observation window

A collision rules out perfect identification from that representation
in the tested conditions. Disjoint sets establish separability only on
this finite noiseless recording. No classifier, stimulus label, moving
window or disconnected waveform is used by the receiver. The coupling is
still hypothetical. These isolated responses never drive the full graph.

Run `python -m simplified_flight.dnovs2_single_scene`. In events.npz
the event coordinates are phase row, arm and absolute tick, zero based.
The two held conditions and their stationary control hold the additional
T4d release fixed after the common prefix.
