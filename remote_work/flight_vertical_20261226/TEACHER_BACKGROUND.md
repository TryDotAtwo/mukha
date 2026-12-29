# Which direct inputs drive the archived dopamine cells?

Before reading the Huang values and decomposing the two short full-network
histories, lock the following comparison. If the counts are already outside
the measured background range under the assumptions below, extending that
same putative baseline cannot repair it. Identify an input to investigate
before any longer memory experiment. No gain, spike threshold or stimulus
timing will be chosen from the outcome.

## Reference and operating points

[Huang et al.](https://doi.org/10.1038/s41586-024-07819-w), Extended Data
[5f](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM15_ESM.xlsx)
and [6g](https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/41586_2024_7819_MOESM16_ESM.xlsx)
supply five-second baselines in PPL1-γ1pedc and MBON-γ1pedc. Use the
pretraining columns before both CS identities, 12 females per cell type.
Report both columns and the within-fly mean. Take the larger observed
maximum across columns as the most permissive empirical comparison.
Five seconds times a mean rate is a count equivalent, potentially
averaged across trials. It is not a population upper bound.

For every cell, a prefix containing N spikes constrains the mean of any
containing five-second record from below by N/5 Hz, even with complete
silence thereafter. Use [350 ms point APL histories](LOCAL_EXPRESSION.md)
and [135 ms point APL](GAMMA_SESSION.md) and [spatial APL](RETINAL_SLOPE.md)
histories. Never count overlapping branches as independent animals.
Only compare the lower limit to the empirical envelope as a conditional
test of **using that prefix as baseline**. These dark-start, illuminated
cockpit transients in a male reconstruction differ from adapted olfactory
baselines in females. An exceedance can rule out that identification under
the envelope. A non-exceedance cannot establish a match.

## Fixed-input intervention

Use the common sham, +12° and lower excitation starting conditions.
Take the point induction prefix and switch to its passive continuation at
the archived split. Join the spatial prefix at the same split to the
retinal-current continuation. These commands differ in the APL operator
and the handling of retinal return current, so do not attribute every
difference between them to APL. Freeze all presynaptic emissions, sum
every signed contribution in source-row order, and retain the full delay,
refractory loss and reset. Verify the point PPL101 voltage and spike
traces and bound the recorded spatial traces before the intervention.
The APLs make direct contacts onto both cells. Bound their spatial output
at every contact between zero and the maximal clipped local release.
Do not fill a missing graded response with an invented spike train.

For each teacher, remove only direct KCαβ, KCγ, or all direct KC arrivals,
one group at a time. Also evaluate the complementary KC-only excitatory
drive with the same APL boundary. The first two groups were implicated
under different olfactory states. Compare count intervals. A disjoint
reduction for both cells singles out a group for further checks. This
is an intervention in the readout at fixed traffic. It does not predict
network compensation, local DA, or the change in a learned action.
