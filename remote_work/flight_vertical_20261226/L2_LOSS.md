# Signal removal differs from a constant background

[Nikolaev et al. (2009), Figs. 4–7 and methods](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0004306) compare temperature-sensitive L2 output disruption with controls at the same temperature. The reported somatic mean over 1–20 s in the restricted group shifted by −3.0 ± 0.8 mV (SD, six cells). Output is temporal SD in the last 800 ms of each one-second response. Their sign convention for the boost is 100 × (intact SD / impaired SD − 1). Their ∼15% figure for R1–6 refers to repeated stimulation. WT, genetic controls, 19°C permissive and 30°C restrictive experiments are distinct. Reduced output is not known to be zero. Other L2 targets and other sources of feedback still matter.

## Retrospective directional check using existing trajectories

The [two spatial inputs](L2_CURRENT.md) at f=1 assign all tonic conductance of the original receptor to its single L2. Erasing **all** that terminal conductance from before the stimulus leaves the [isolated trajectory](../../docs/WT_TRANSFER.md) starting at its own equilibrium. This is a maximal local intervention in this model. Removing just the variation keeps g_dark and corresponds to the old tonic branch, a separate diagnostic. Reuse the same 980 digital samples in all cases. Report loss minus intact mean on the whole record. For SD, use its last 800 samples at 1 kHz (time stamps 180–979 ms). Show the full-record SD separately for sensitivity to startup. Neither voltage data nor additional simulation is needed. Only compare directions. A nonnegative mean change or nonpositive gain fails the respective direction on this input. If signs depend on the input set or window, show both.

This is an intentionally limited proxy. The supplied LIC is simulated from a different study. No new warm-genotype parameters, degree of block, exact van Hateren sequence, 20 repeats, adaptive molecular input, 10 kHz measurement, or matched animal are supplied. The inferred WT reference here is −57.2 mV in darkness. The Nikolaev selection required potential below −60 mV in darkness, as well as sufficient light response. The proxy therefore cannot receive a physiological pass even if both signs agree. The mean-effect direction was already known and a depolarizing reversal was assumed. The SD direction is the more informative contrast.

## Result

[Saved-trajectory contrast](https://github.com/TryDotAtwo/mukha/actions/runs/52127497674/job/161186342538). The mean is loss minus intact, whereas the gain is intact over loss relative to one.

| Inputs | Control | Mean change, mV | Last 800 ms gain | All 980 ms gain |
|---|---|---:|---:|---:|
| One | Remove | −1.719 | −17.08% | −16.57% |
| Five | Remove | −1.176 | −12.21% | −11.87% |
| One | Hold | +0.154 | +1.69% | +1.60% |
| Five | Hold | +0.697 | +7.67% | +7.32% |

Only removal gives the reported mean direction. It gives the opposite SD direction in both spatial conditions and both windows. Holding instead of removing would conceal that problem. This rejects interpreting this particular projection as evidence of the reported gain. A delayed feedback input constrained independently, the recorded light train and a matched endpoint including background and adaptation remain necessary. The scores are for one digital current, not biological replicates.

[Данные и расчёты](https://github.com/TryDotAtwo/mukha/releases/tag/retinal-return-20261227) · [График](https://github.com/TryDotAtwo/mukha/releases/download/retinal-return-20261227/visual.png)
