# Separate the end of heating from stopping the simulation

The original warm arm drives the arista from the fixed onset through
the end of each continuation. Stopping induction does not stop that
drive. A different condition cannot resume its checkpoint. Keep the
historical arms intact. Add a finite stimulus to the ordinary molecular
session, with an absolute start and **exclusive** stop fixed before the
run. The unchanged thermal interface models an instantaneous change
between two experimental temperatures. It has no tissue cooling law.

## Decision and test

Use the first physical interval following the already archived
[nonempty sham checkpoint](MARK_CONTROL.md) for a diagnostic pulse.
The next full vehicle interval must run with no heat and no new induction.
Use the smallest possible duration in each phase. These intervals test
switching under load and cannot supply a biological training schedule.
The active pulse must reach the sensory state. Compare VP2 voltage at
the cut to the identical-clock no-heat record where available. Check
that a local mark has been written above passive decay. Continue in a
fresh process from the pulse end and require exact continuous/restored
state, vehicle, molecular streams, voltages and events. Include the
mark-only passive calculation from the nonzero checkpoint. If the
storage law, arista or event path is insensitive, record the limitation.
The minimum return to ambient is one vehicle interval and **not** the
required ten-second recall. Never infer a learned response from this
engineering check.

## Interface

Use `--vision molecular --condition scheduled-no_current` in place of
`sham-no_current` with the same graph and sensor options. Other supported
transmitter modes retain their names after the hyphen. Pass
`--exposure-plan file.json` on all legs. The JSON keys are `schema`
(`molecular-exposure-v1`), `first_tick`, `stop_tick` and `arm`, plus the
arm-specific fields below. Both times are absolute neural ticks on
the physical step grid. Use `--fork-sham --restore <snapshot>` only for
the initial branch from a sham run at the first exposure tick. A new
simulation can also start at zero with its own scheduled input.
Subsequent restores require the same complete stimulus definition.

* `pulse` supplies a constant diagnostic exposure during the window.
* `contingent` uses the same strict circular-error rule as the
  [lesson](../../simplified_flight/lesson_runtime.py) with
  `target_rad` and `heat_error_rad` supplied by the external experiment.
  Only the apparatus reads the pitch held before the step.
* `yoked` and `induction_off` require `donor_heat`, one boolean per
  **vehicle** interval in the window. Use another contingent donor
  for yoking and the recipient's own contingent exposure for induction
  off. These commands do not validate the provenance of the assignment.
* `movement_only` retains its natural movements without heating. The
  paired scoring protocol must independently establish movement matching.

Choose `--artificial-gamma1 induction` for all training arms except
`induction_off`, which requires `inference`. The window itself disables
new induction on both sides. It cannot be mixed with `--induction-until`.
Use `inference` for a new readout process, optionally with
`--probe-gamma1-mark keep` or `erase` once the window has closed. A
mark control does not change the existing releases in transit.

For scheduled runs the ordinary vehicle series also contains the held
angle, heater flag and actual induction flag. These columns never
enter motor decoding. The physiological transfer, donor matching,
held-out starts, acquired control and retention still require separate
evidence.

## Result on the full graph

[Analysis code](../../simplified_flight/finite_exposure_check.py) ·
[All measurements](../../reports/finite_exposure.json) ·
[Archived states and traces](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/eba7c67d9b566f29fbd7ca395bce3fd352053105/flight/finite-input-20261229)

The [scheduled command](https://github.com/TryDotAtwo/mukha/tree/c3497496b61b7845cacb60b90d1906c6f8d63a14)
started at 1150 from the ordinary sham branch of the
[existing session](GAMMA_SESSION.md). The graph has 167,216 bodies,
25,587,572 retained pairs and 766,586 graded replacements. This arm
uses point APL, molecular vision and the lower bound on muscle
excitation. The input was 30 °C for [1150,1200), then 25 °C for
[1200,1250), with new induction off for the second interval. A separate
inference process restored tick 1200, with 777 point events and 101
nonzero local releases pending. All 96 fields at tick 1250 and all
four arrays over the second interval agreed in dtype, shape and bytes.
The 770 positive marks matched the iterated passive decay exactly.
The runs took 84.38 and 66.40 s total on the remote CPU, including
37.88 and 36.98 s setup. No long CPU rollout was attempted.

**None of the 770 positive induction increments can be attributed to the
pulse in this check.** At the cut, six of seven VP2 voltages differed from
the reconstructed ambient comparison, by up to 0.23891 mV. The seven
reconstructed pulse rows match the measured terminal voltage, trace and
readiness at both boundaries. The only change in the entire emitted spike
record during induction is the spike of left TRN_VP2 339719 at 1188
instead of 1189. Its first possible point arrival is 1206. The changed
cell is neither a selected presynaptic cell nor a teacher. All 1,692
pairs have identical input histories, starting states and induction
flags. Their deterministic local states therefore coincide by induction,
without a new control run. Equal aggregate mark counts alone would not
prove this. The two initial states after the temperature pulse do differ
elsewhere, including delayed spikes. Later activity is not a test of
memory acquired through this pulse. No duration is inferred for training.

Use `origin/induce` from the earlier archive, with the original graph
and FlyMimic assets already present in resources. Use the archived
`pulse.json` or construct it from the absolute parent time and one
vehicle interval. New outputs need fresh folders.

```sh
python -m simplified_flight.pitch_session --vision molecular --condition scheduled-no_current \
  --inputs resources --reuse --motor-transfer lower --tilt 12 --exposure-plan finite/pulse.json \
  --fork-sham --restore origin/induce/checkpoint.npz --artificial-gamma1 induction \
  --cut 1200 --end 1250 --output finite/continuous
python -m simplified_flight.pitch_session --vision molecular --condition scheduled-no_current \
  --inputs resources --reuse --motor-transfer lower --tilt 12 --exposure-plan finite/pulse.json \
  --restore finite/continuous/checkpoint.npz --artificial-gamma1 inference \
  --end 1250 --output finite/restored
python -m simplified_flight.finite_exposure_check finite origin/induce resources
```

The archive stores each identical NPZ once. When reproducing the
comparison from the archive supply the identical paths listed in
`identical.json` as hard links. The comparison before publication used
the two files created by the two independent processes.
