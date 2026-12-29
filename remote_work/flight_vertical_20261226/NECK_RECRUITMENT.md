# Is there an endogenous signal to turn the head?

Use all neck motor cells (subclass `nm`) in the published [census](../../reports/malecns_motor_candidates.csv)
and the two uninterrupted [molecular recordings](https://github.com/TryDotAtwo/mukha/releases/tag/visual-sustained-20261229).
No new flight. The joints in these records have passive mechanics. A signal at
a motor cell could motivate a later intervention but is insufficient evidence of
a head turn or of generalization from a single pair of starts.

Before opening the recordings, select two anatomical candidates from
[comparative connectomics](https://www.nature.com/articles/s41586-025-08925-z).
ADNM2 has a proposed yaw action via TH2, which may also receive CB0705.
FNM2 is a candidate adductor with upward and inward action. The proposed
targets depend on homology. Neither signed moment arms nor the missing
partner are assigned in the simulator. L and R below label soma sides.
An upward common component cannot alone realize both signs from rest
under fixed nonnegative twitch responses. Test a possible antagonistic
component of each pair separately. No fitted drive, threshold or delay.

For a *complete* twitch tail, a common shape and positive gains give
a net differential impulse proportional to R − kL, k > 0. For totals
(L₋,R₋), (L₊,R₊), opposite signs are possible at one fixed gain ratio
exactly when R₋L₊ ≠ R₊L₋. The two zero crossings must be distinct,
including zero and infinity. A silent pair on either start yields zero
determinant. Also report unit ratio separately.

Through the actual endpoint, with a common nonnegative unit-area causal
linear twitch and equal gains, the two integrated impulses are convex
mixtures of matched cumulative R − L prefixes, including zero for mass
outside the window. Test whether *any* such mixture has opposite signs.
One opposing prefix suffices. Otherwise the only possibility is a
noncollinear pair of nonzero prefixes in opposite closed quadrants,
since a segment between them crosses the axes at distinct weights.
This is an existence bound. It grants kernels without evidence of their
biological plausibility and never selects one for control.

## Result

The [readout](https://github.com/TryDotAtwo/mukha/actions/runs/52448172590)
found 148 and 152 spikes at −12° and +12° in 350 ms. In each arm 22 of 44
neck cells fired. [Body times](../../reports/neck_activity.json) differ.
ADNM2 emitted nothing on either side. FNM2 L then R fired once each, at
1075 then 1082 and 1093 then 1107. Any fixed positive gain ratio gives
the same full-tail difference on both starts. With equal gains the only
matched cumulative pairs are (−1,0), (0,−1) and (0,0), so the finite test
also excludes opposite impulses. This leaves dynamic torques with distinct
kernels, other muscles, joint feedback and pose dependence unresolved.

Separately, [VFB CB0705](https://www.virtualflybrain.org/term/FBbt_20004433/)
lists GNG276 (11879,12342) and GNG283 (12097,231558). Only 231558 fired,
at tick 1063 in the positive start. Neither assignment gives impulses on
both starts alone. [CvN7 stimulation in two postures](https://www.nature.com/articles/s41586-024-07222-5)
is a more direct pitch constraint. Both CvN7 cells (10754,556449)
were silent here. Keep all of these observational tests separate from
physical neck actuation. A signed constant per spike would require independent
muscle and posture evidence.
