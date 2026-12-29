# Posture and motor timing

Both [histories](AMBIENT_LIVE_RESULT.md) recruited the same cell three times.
Replay both motor trains at each initial pose. Require the observed diagonal
to reproduce every body and vehicle row. Compare the applied command, mean
and final absolute error to same-pose motor-off. A consistent sign across
trains at a given pose would make timing alone insufficient to explain
opposite outcomes for these schedules. A reversal would establish timing
sensitivity at fixed count. The optical loop is disconnected in replay.

Reconstruct all six observed voltages and spike trains from the incoming
rows with the original signed units, delays and refractory drops. Report
the spikes of all annotated bilateral primary tibial motor pools separately.
Hold the upstream history fixed. For a silent cell, bound its first spike
after ten seconds by giving every excitatory terminal its most positive
allowed change and every inhibitory terminal its most negative change,
including passive decay through the probe. Until a first spike the positive
linear filters preserve this order. If the envelope stays below threshold
the terminal mechanism is excluded for this history. Otherwise recruitment
and learning remain unproven. The uniform constant excitation multiplier
under unchanged inhibition is diagnostic only.

This avoids another neural run and can redirect work from the terminals to
upstream recruitment. It cannot exclude changes elsewhere, different states,
unobserved sensory channels or another learning mechanism.

## First discrepancy

The [initial comparison](https://github.com/TryDotAtwo/mukha/actions/runs/52422468493)
stopped at body sample 26 in the positive pose. Recorded knee opening was
2.9579893365034136 rad, replay 2.957989336503414 rad. This precedes any
neural spike. The knee angle is computed from the three landmark positions
and is unused by this recording's pilot. Preserve the exact comparison
for every output, including this field. Record the first differing index
and maximum differences by column. Report any discrepancy as a failed
exact replication in that field. Independently compare both schedules to
a freshly realized zero train in the same job. Such within-job effects
do not certify reproduction of a mismatched archival trace. Evaluate the
voltage and event replay independently from the physical comparison.

## Result for the sustained visual input

In the [second job](https://github.com/TryDotAtwo/mukha/actions/runs/52422745047)
both observed diagonals matched all posture and vehicle samples numerically.
Both motor-off records matched. The first job's discrepancy remains unexplained.
The signed lever change was nonpositive in every schedule and pose, with
only the rear contact active. Swapping spike times changed the magnitude
and onset of the effect. Both schedules worsened negative pitch and slightly
improved positive pitch at the end of this 350 ms observation.

| Pose | Three spikes recorded at | Min applied Δ | Mean absolute error Δ, ° | Final absolute error Δ, ° |
|---:|---:|---:|---:|---:|
| −12° | −12° | −0.02668 | +0.00129222 | +0.00821337 |
| −12° | +12° | −0.03437 | +0.00021717 | +0.00231122 |
| +12° | −12° | −0.00233 | −0.00003193 | −0.00030011 |
| +12° | +12° | −0.00721 | −0.00000274 | −0.00007166 |

The [incoming-row replay](../../simplified_flight/pitch_crossed.py) matched
all 42,000 voltage samples and all spikes of the six motor neurons.
Even the relaxed terminal envelope for the four connected right flexors
never exceeded −51.99999999999 mV in either fixed history, with a strict
threshold of −45 mV. Body 1050031705 received no positive event. The
second right extensor 804257 stayed at or below −46.2308 and −45.4944 mV
respectively. Changing the last synapse under these assumptions cannot
make those silent cells fire. Upstream recruitment and new inputs remain
open. The engineering gain interval is specific to this rule.

The stored journals also include a fifth annotated right flexor 1050189039
outside the six-cell decoder. All five were silent. Left extensor 800636
fired seven and nine times respectively and was outside the right-hand
stick coupling. No new mapping was inferred from these observations.

[Measured traces and bounds](https://github.com/TryDotAtwo/mukha/releases/tag/pitch-crossed-20261229)
· [Crossed trajectories](https://github.com/TryDotAtwo/mukha/releases/download/pitch-crossed-20261229/visual.png)
