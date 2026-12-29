# Does previous induction affect the output of a passive read?

The [previous test](GAMMA_SESSION.md) changed the induction switch during
readout. Here both arms have induction disabled. Reuse its original
`induce/checkpoint.npz` at tick 1150 and the measured passive
`express` continuation through tick 1349 as keep. The public parent is
[local-session](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/main/flight/local-session-20261229).
The split, duration and two targets are fixed by that test. Run only the
missing arm through the ordinary command in a clean process.

```sh
python -m simplified_flight.pitch_session --inputs resources --reuse \
  --vision molecular --tilt 12 --condition sham-no_current --motor-transfer lower \
  --end 1350 --restore origin/induce/checkpoint.npz --artificial-gamma1 inference \
  --probe-gamma1-mark erase --output erase
```

Immediately after restore change only m on the 1,692 selected pairs.
The matching `keep` option records the operation without changing state.
Keep x, c, r, drive, pending emissions, optics, plant and all clocks.
No new heat is applied. Ongoing ambient activity can still drive the teacher.
An old emission is immutable, even when its original mark is erased.
At the split, 131 of 138 queued nonzero releases belong to pairs with
positive marks, so clearing the release queue would change the input.

Expect an increase in immediate release at the first new cue on a marked
pair with available resource. Later resource depletion can change the sign.
Compare first release changes, arrivals after the original 18 ticks, both
MBON voltages and exact spike times separately. A changed emission at
1150 cannot affect an arrival before 1168 or membrane integration before
1169 under the declared point phases. Reconstruct each actual target input
from its spike history including the pre-split emissions and the ordinary
residual on partial pairs. Require exact agreement with each observed
target voltage, spike and emitting pair's terminal local state and release
ring. Report changes downstream separately from effects at the synapse.
A changed voltage need not change a spike. This short sham continuation
cannot establish learning, specificity or 10-second retention.

## Observed effect of the prior state

[Session at 4a4ddc7](https://github.com/TryDotAtwo/mukha/blob/4a4ddc75363b298e989ada2ac110030a8d5f66a5/simplified_flight/molecular_session.py) · [Comparison](../../simplified_flight/gamma_mark_check.py) · [Measurements](../../reports/gamma_mark.json) · [Passive erase archive](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/625f50380708c431341755a2e721c9b8febec93c/flight/mark-probe-20261229)

The existing passive continuation used the ordinary no-op at the split.
Only erase was missing. The fresh process restored the same 167,216
objects, 25,587,572 pairs and 766,586 graded ownership records at +12°.
It erased 567 positive marks. Both continuations absorbed 24,275 photons
and recorded 903 dark proposals. The direct target-row reconstruction
using the actual event histories agreed exactly for all MBON voltages
and thresholds, and for each emitting pair's terminal state and queued
releases (1,155 pairs for keep and 1,153 for erase). The scalar release
equation is shared with the live implementation.

| Target | First changed emission | Release keep → erase | Changed arrival | First voltage change | Changed spike times keep → erase |
|---|---:|---:|---:|---:|---|
| 11402 | 1150 | 0.668528 → 0.685349 | 1168 | 1169 | 1277, 1311, 1347 → 1276, 1309, 1342 |
| 10704 | 1151 | 0.672777 → 0.690033 | 1169 | 1193 | none |

The first changed event anywhere was the earlier 11402 spike at tick
1276. The subsequent histories diverged. A missing event counts as zero
in the release comparison, so later maxima combine timing and amplitude.
The two continuations had 9,093 and 9,082 spikes respectively, differing
at 269 (tick, body) positions across 137 bodies. Neither MBON changed
its count. The thermal command stayed off at 25 °C. No monitored foreleg
motor spike, applied control or vehicle state changed. The lower bound
on excitation is zero by definition. The knee observation differs by
at most 4.45 × 10⁻¹⁶ rad across hosts, with knee feedback disabled.
See the [observation arithmetic](RETINAL_SLOPE.md).

This isolates a short-lived effect of a mark produced at ambient
temperature. It did not require heat, a task or action-dependent teaching.
[The ten-second bound](LOCAL_EXPRESSION.md) still applies to this law.
Use `python -m simplified_flight.gamma_mark_check` after placing the
archived induce and express directories under origin/ and extracting
the erase archive at the checkout root.

## Does the changed output return to the teaching cells?

Two PPL voltages changed during the same passive read. To distinguish
direct MBON feedback from the rest of the recurrent network, reconstruct
both signed incoming rows with all observed events. Require exact
threshold and voltage histories first. Then exchange only the two MBON
spike histories between the branches, holding every other presynaptic
train as observed in its own branch. Compare the first changed input,
voltage and spike in each cell. A shift with the exchanged timing
identifies sensitivity of that row to direct feedback. A shift persisting
with the same MBON timing requires other inputs on that recording.
The intervention is conditional on those histories. It cannot identify
a closed-loop response after removal of the connection.

## Conditional feedback result

[Executable exchange](../../simplified_flight/gamma_mark_feedback.py) ·
[All four histories per target](../../reports/gamma_mark_feedback.json)

Both intact PPL rows reconstructed every voltage and spike, covering
5,400 voltage samples across the two cells and two histories.
The traces contain 135 monitored foreleg candidates, eight of which
fired in this window. None of their voltages differed.

The changed MBON11 source 11402 has 66 contacts onto 11327 and 65
onto 11900. In this point hypothesis they all carry the same
−0.275 mV coefficient per contact. Source 10704 has the same
train in both branches.

* On 11327, exchanging just the MBON trains changes incoming activity
  at ticks 1294/1295 and 1327/1329. The 1274 and 1311 spikes leave
  this cell refractory until 1296 and 1333, respectively. All four
  arrivals are discarded. The final changed emissions arrive outside
  the recording. No direct voltage change is possible on either of
  the two fixed backgrounds. Other presynaptic changes shift the final
  PPL spike from 1346 to 1347 with either MBON history.
* On 11900, the preceding spike was at 1271. This cell is already
  receptive at 1294. Swapping only MBON trains shifts voltage at 1295
  by up to 0.08827 mV over the comparison. Other inputs first change
  voltage at 1339. Neither exchange changes a threshold decision.

This identifies a return path through **other presynaptic events** for
the changed 11327 spike in this session. It does not identify a local
dopamine concentration. The teacher signal can depend on the earlier
mark even with new induction disabled. The command
`python -m simplified_flight.gamma_mark_feedback` uses the same
extracted folders and graph as the readout comparison.
