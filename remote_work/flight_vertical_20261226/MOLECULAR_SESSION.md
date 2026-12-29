# Reproducible physical session with continuous molecular eyes

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52434845258) ·
[Implementation](../../simplified_flight/molecular_session.py) ·
[State and timings](held_manifest.json) ·
[Archive](https://github.com/TryDotAtwo/mukha/releases/tag/molecular-pitch-20261229)

Run in an isolated remote workspace. The second command is a new process.

```sh
python -m simplified_flight.pitch_session --vision molecular --inputs resources --condition sham-no_current --motor-transfer lower --tilt 0 --cut 150 --end 250 --receptor-trace --output continuous
python -m simplified_flight.pitch_session --vision molecular --inputs resources --reuse --condition sham-no_current --motor-transfer lower --tilt 0 --restore continuous/checkpoint.npz --end 250 --receptor-trace --output resumed
```

This uses the published MaleCNS graph, bilateral visual relays, L2 feedback,
independent receptor streams keyed uniformly by base seed and body ID,
and the held, mirrored foreleg model. The former pulse-specific seed exception
does not apply. It runs without the old 350 ms comparison recordings.
The lower endpoint supplies no active muscle excitation without
calibration. A diagnostic knee drive requires explicit physical parameters.
The trial had no such drive. Contact forces were observed by the recorder.

Each exposure spans four physics steps of 50 neural ticks. Split one step
before a visual refresh, continue the already sampled photons, and cross
the next exposure. The first run failed while serializing the molecular
metadata. The corrected run reproduced all 94 terminal archive entries
and all six arrays in each of the two subsequent trace files, matching
types, shapes and bytes. After the split there were 12,181 absorptions and
477 spontaneous proposals. Zero neural spikes occurred, so this covers
molecular, graded and physical continuation. Spiking queue continuation
has separate evidence. Induction, spatial APL and learned behavior remain
outside this test.

Recording flushes at exposure and requested checkpoint boundaries.
Dense receptor voltage and photon counts are opt-in. No earlier trace
is required for continuation. The continuous run spent 15.879 of 18.270
stepping seconds inside the molecular eye advance. The final 50 ticks
spent 2.729 of 3.249 s there. Timings include observation overhead and
early compilation. The complete first process took 37.74 s including
setup and recording. Its peak resident memory reached 2,100,532 KiB.
These measurements cover the first 25 ms, before later adaptation and
spiking. The conditional computational priority is molecular processing
while preserving the same ordered reaction and random streams.

## Matched execution of the ordered eye

[Paired execution](https://github.com/TryDotAtwo/mukha/actions/runs/52438966726) ·
[Timings and discrepancies](../../simplified_flight/eye_timings.json) ·
[Selector](https://github.com/TryDotAtwo/mukha/actions/runs/52439999101) · [Decisions](../../reports/eye_choice.json)

The same public command accepts `--retinal-execution auto`, `reference`
or `batch`. The batched path keeps each cell's own random streams,
orders reactions within the cell, and waits for the complete retinal
surface before feedback. On one four-lane worker, continuing the
same archived tick 150 to 250 gave byte-identical arrays for both
implementations on that host. This includes 94 final fields and six
fields in each of the two windows, 12,181 photon absorptions and 477
spontaneous proposals. There were no point spikes.

In the last 50 ticks, retinal work took 4.104 s in the reference and
0.552 s in batch. Complete stepping of that window took 4.891 and
1.263 s. Neither ratio is a speedup claim for a complete episode.
The cold processes used 44.498 and 56.753 s respectively, including
unequal staging. The planner charges the observed staging imbalance.
For the matched 28,318-class start it chose reference for 100 ticks
and batch for 3,350 ticks. These were decisions only. Extrapolation
uses the measured marginal retinal cost, with a single compatible
observation and no information about variation across adaptation states.
It did not request an extra timing trial.

**Portability limit.** Both paths differed from the older recording on
another runner in the same 18 terminal fields. The largest observed
terminal voltage discrepancy was 7.11 × 10⁻¹⁵ mV. The knee opening
differed by 4.44 × 10⁻¹⁶ rad on row 35 in the **second** trace
[200,250). The archived continuation is not byte-exact across those
hosts. Equality between implementations is a distinct same-host result.
