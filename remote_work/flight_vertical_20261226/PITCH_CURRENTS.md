# Direct premotor transmission after continuous visual input

The [retained gain bound](PITCH_CROSSED.md) excluded a terminal-only change
for the currently silent motor cells. Determine whether any removal of
inhibition would suffice on these fixed trains, independently of how the
training rule treats those synapses. Resolve the measured contribution by
body and published transmitter. Rank negative contributors by their integral
over the entire observed interval, reporting all of them. Bound removal of
all negative current using the remaining positives alone. Also show a
separate optimistic factor of two on those positives. For glutamate only,
bracket zero and a positive current of the same magnitude to determine
whether the assumed sign can affect feasibility. No such intervention
changes the base network. The signed model does not determine receptor
identity or the actual sign in any cell.

Independently inspect the original [Cheong panel](https://elifesciences.org/articles/96084/figures#fig7)
for serial label positions and the [Azevedo deposit](https://doi.org/10.5061/dryad.76hdr7stb)
for the single-spike table. A class label alone does not supply a force.

## Result

[The replay](https://github.com/TryDotAtwo/mukha/actions/runs/52423635961/job/162165574891)
used the original consensus transmitter table and the same delayed spikes.
Listed are the highest voltages without inhibition, followed by the highest
with twice the original positive input and zero inhibition. Columns give
the poses in the order −12°, +12°. Source identity is ranked separately by
integrated negative contribution for each of the two observations.

| Body | No inhibition (mV) | Doubled excitation alone (mV) | Largest negative contribution in both |
|---:|---:|---:|---|
| 804257 | -47.5958, -47.4426 | -43.1917, -42.8852 | 903573 gaba IN13A006 |
| 810098 | -50.5785, -50.6468 | -49.1569, -49.2935 | 800551 gaba IN19A015 |
| 821635 | -50.6589, -50.6835 | -49.3178, -49.3669 | 904246 gaba IN12B018 |
| 827188 | -51.7487, -51.8399 | -51.4973, -51.6798 | 904246 gaba IN12B018 |
| 1050031705 | -52.0000, -52.0000 | -52.0000, -52.0000 | 800551 gaba IN19A015 |

The best of the four connected flexors reached −49.1569 mV even under
the joint relaxation. The strict threshold is −45 mV. Reversing just
the glutamate sign at fixed magnitude while preserving all other input
also failed to recruit a flexor. Both leading inhibitory sources have a
GABA consensus label. No removal of these two sources at the recorded
terminals can explain the missing activation with the current amplitudes.
Suppressing cells in the recurrent network could change the input history
and is a different question.

[All per-cell summaries](motor_input_summary.json) · [Source and observer](../../simplified_flight/pitch_source_currents.py)
· [Independent assignment of the extensor groups](../../docs/MOTOR_MAPPING_EVIDENCE.md#serial-labels-from-the-original-figure)
