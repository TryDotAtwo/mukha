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
