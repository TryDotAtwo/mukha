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
