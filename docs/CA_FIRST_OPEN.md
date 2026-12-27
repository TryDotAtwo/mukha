# What calcium can change before the first opening

## Biological question and decision

[Chu et al. 2013, Fig. 6 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC3628032/) lower extracellular Na with 10 or 20 mM intracellular Na in a −70 mV clamp. The WT **detected** dark-event rate increases by a factor of about two to three across the manipulation, while mean event amplitude falls. They report 3.1 ± 0.2/s for 10/120 mM intracellular/extracellular Na, and 2.23 ± 0.05 versus 1.86 ± 0.14 pA at nominal 55 and 180 nM cytosolic calcium. Use 10/120 and 10/80 mM for the two-arm directional check (the 80 mM manipulation is explicit in panel D). Do not assign the full series maximum to that one comparison. The published text uses both 1.5 µM and a stated limit above 1 µM. This test does not need a precise maximum cytosolic concentration.

The reference [VisTrans source](https://github.com/FlyBrainLab/VisTrans/blob/ba096778d4bd895a0e0fab02b9c519c5941bc82b/vistrans/NDComponents/PhotoreceptorModel.py#L318-L405) gives exchanger terms proportional to extracellular sodium cubed in the denominator and intracellular sodium cubed in the numerator. The [optimized constants](https://github.com/FlyBrainLab/VisTrans/blob/ba096778d4bd895a0e0fab02b9c519c5941bc82b/vistrans/NDComponents/PhotoreceptorModel.py#L680-L688) are hard coded. Restore just these ratios, preserving the original rounded expressions at 8/120 mM and the original external calcium of 1.5 mM. This is a hypothesis about portability of the equations, with no refit. Free microvillar Ca in VisTrans and cytosolic estimates in the paper are distinct. The former is floored at 160 nM.

## First-opening inequality

Condition on one newly active Gq and no further activation on this site. Start with identical pools and calmodulin occupancy, no pigment, PLC, DAG or open channel. Work at fixed −70 mV and slow state 1. Stop on first opening, exhaustion or leaving the supported state space. Use the mathematical transition law, not a claim about all floating point paths or a fixed deadline.

Let b be bound calmodulin in mM (0 ≤ b ≤ 0.5). Before opening the local calcium in mM is

    c = max(0.00016, (0.0795979 (Na_i / 8)^3 + 22 b) /
                     (1060 − 120 b + 179.0952 (Na_o / 120)^3 exp(39.60793 × 0.070))).

Uniformly for Na_i ≤ 20 and nonnegative Na_o, c ≤ (0.0795979 (20/8)^3 + 11)/1000. This holds even if all exchanger removal is lost. Let M be 1 + 11.5 u²/(1+u²) at that upper bound with u = 3.3333333333 c. M bounds the ratio of positive-feedback opening multipliers because the denominator's multiplier is at least one.

In the [conditional law](../reference/grouped_vistrans.py) the common (S+LA)/S acceleration can be removed by a state-dependent time change for the probability of **ever** opening. At zero light the first nonzero branch is calcium binding. Even at the largest supported integer occupancy and minimum c its weight exceeds EPS. Subtract EPS there. The implemented unbinding weight 9936 × 0.00055353 b_count is below the compact 5.5 b_count. With the remaining branch sums equal in real arithmetic the unused tail is a null event. Thus these details do not truncate the PLC, DAG or opening rates. Null trials may be discarded. This step would not preserve arrival times, finite observation windows or an external second activation.

Compare raised Na_i or lowered Na_o to control in the resulting chemical time. Suppress the first-opening transition just while constructing the pre-opening path. Couple the unit birth and death steps of bound calmodulin. At equal occupancy calcium binding has the larger or equal rate in the intervention, and unbinding has the same rate. When occupancies differ a single jump cannot cross the other chain. The intervention therefore has at least as much bound calmodulin up to exit. Its negative feedback cannot decrease. Couple the Gq-to-PLC step identically. Once present, this single PLC produces DAG at rate 1300 and inactivates at rate 144(1+11.1 f_n), so its active interval in the intervention can be taken inside the original. Couple the common births and let excess DAG disappear by its own deaths. At equality the intervention has at least as fast DAG loss, 4(1+37.8 f_n) per molecule. Its DAG count never exceeds control. If the high-occupancy chain reaches unsupported occupancy first, its opportunity to open ends there.

Consequently the integrated hazard H for the first opening satisfies H_high ≤ M H_control, since the other factors are the fixed channel count and the number of DAG pairs. By concavity, 1−exp(−M H) ≤ M (1−exp(−H)). Taking expectations gives

    P_high(first opening before exit) ≤ M × P_control(first opening before exit).

This excludes a twofold boost **at that stage** through the stated exchanger and calcium terms alone. It also applies to an ordered distribution of starting occupancies. It is not a bound on a second opening, detection, whole-cell event rates, altered Gq activation, or the fly's unobserved concentration at a release site.

## Separate whole-cell diagnostic

For 100 s preserve the [identical proposal times, sites and inactive slots](DARK_GQ.md) in the two baths. Compute whole-cell current, excursions across 0.5 pA on the native clock, average excursion peak, charge and channel occupancy. One stochastic trace per bath can reveal a large discrepancy. It cannot resolve a small effect or reproduce manual selection. Report both ratios and their signs. Keep downstream channel kinetics and the input hypothesis fixed. Do not tune calcium to reproduce the paper.

## Results and limits

[Computed constants and comparison](https://github.com/TryDotAtwo/mukha/actions/runs/52129812016/job/161193749484). The minimum pre-truncation binding weight is 0.00140837 at occupancy 903. The uniform upper cap is 12.244 µM with M = 1.019124 rounded upward. For the selected 10/120 to 10/80 comparison the cap is 6.034 µM rounded upward and M ≤ 1.004650. Both bounds concern the chance of *any first opening* in the specified isolated process. For example, a probability of 0.5 could at most rise to 0.502325 under the latter bound.

| Bath, internal/external Na in mM | Sites opening, one proposal only | Total openings | Threshold runs/s | Mean peak magnitude pA | Charge pA·ms |
|---|---:|---:|---:|---:|---:|
| 10/120 | 711 / 1,420 | 2,532 | 6.90 | 1.561 | 31,237 |
| 10/80 | 689 / 1,420 | 2,568 | 6.66 | 1.680 | 22,130 |

The ratio of counts is 0.965 and of mean peaks 1.076. Neither direction matches the experimental trend in this single comparison. The same 1,494 inputs were accepted. The intracellular draws were independent between baths. The apparent small inversions do not establish the signs of population means. This observation compares whole traces and cannot falsify or certify the first-opening inequality by comparing two empirical fractions. The original [absorption check](https://github.com/TryDotAtwo/mukha/actions/runs/52129812052/job/161193749458) also passed.

Discriminating evidence would be an event-resolved recording with the actual detector or independently constrained baseline noise and bandwidth during the sodium intervention, plus a constraint on the fraction of single Gq activations that open channels. The published counts alone cannot distinguish a change in source frequency from a change in transduction or event recognition.

[Архив](https://github.com/TryDotAtwo/mukha/releases/tag/retinal-dark-20261227) · [График](https://github.com/TryDotAtwo/mukha/releases/download/retinal-dark-20261227/visual.png)
