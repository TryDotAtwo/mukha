# Bilateral vertical transmission and local sign test

The [real graph census](EYE_GEOMETRY.md) exposed two restrictions in the input. Make the bilateral profile explicit in Topology. Extend OFF input to every T5c and T5d by the same upstream type rules, regardless of hemisphere or eventual VS target. Include the type-defined T4d→VS, T4c→LPi3-4, T4d/T5d→LPi4-3 and the two opposing LPi projections plus the axonal LPi3-4→T4d/T5d and LPi4-3→T4c/T5c hypotheses. Only existing annotated pairs change owner. Each pair is removed from point delivery exactly once. Keep the old profile available. Untested contacts remain on the point path. Transferring the existing cholinergic and inhibitory conductances to these additional pairs is a hypothesis. A single voltage compartment for synapses on different anatomical structures is a limitation.

## Discriminating calculation before any long simulation

From [the recorded signs](OPPONENT_OBSERVATIONS.md), increasing c activity alone should raise LPi3-4 and suppress VS and LPi4-3. Thus holding it at rest should give the recorded signs. The d input should excite VS. Test the derivative with respect to a perturbation visible to the release mechanism alone after passive decay at rest, in mV per mV. The perturbation leaves the stored T voltage unchanged at injection. It does not clamp the return. A c or d column drives that family uniformly. Also retain the individual columns. This checks a conditional prediction for known direction-selective activity. It does not assume the grating creates such activity, simulate TNT baseline changes or convert ArcLight into voltage.

With A the passive decay, G the total baseline rate, I the sum of each rate times its driving force E relative to rest, define f(G) = (1−exp(−dt G))/G. A tick maps the input voltage displacement u to exp(−dt G)u + f(G)I minus the tonic term. Linearized sensitivity to a single rate is h = f(G)E + f′(G)I. Each pair with contact-scaled maximal rate w contributes A h w / [4 rise (1−A exp(−dt G))] to the static return matrix M. This uses the existing sigmoid at its midpoint and includes upstream contributions to the shunt. Both release filters and the delay have unit static gain.

Flip signs for T4d, T5d, LPi4-3 and VS. Require nonnegative transformed weights. VS has no outgoing graded edge here. Eliminating T cells leaves Q = M_LL + M_LT M_TL on LPi cells. For a positive linear system the absolute gains of the stable filters at every frequency are bounded by their DC gains. A positive vector h satisfying Qh < h suffices for stability, including finite causal delays. Obtain h by solving (I−Q)h=1. If the spectral radius exceeds one, the positive return along the real transform falls continuously to zero as z increases from one, yielding an unstable root. A unit root is marginal. Results are numerical, confined to the local linearization with the remaining inputs held.

Hold the axonal or inter-LPi variation separately and together while retaining their resting conductance. These controls distinguish direct excitation from the two possible inhibitory returns without a gain sweep. Do not infer global nonlinear stability from this result.

## Outcome

[Run 52139178414](https://github.com/TryDotAtwo/mukha/actions/runs/52139178414/job/161223835399) placed 764,258 anatomical pairs under graded ownership before binding the external molecular return. Coverage of every T5c/d cell brings Tm→T5 to 76,134 pairs with 1,674 left and 1,666 right targets. This includes cells outside the initial VS endpoint survey. The joint calculation uses the existing tonic loads at rest, including ON input. It excludes spikes, spatial APL and induction.

| Dynamic connections retained | Reduced return radius | d VS slope | c VS slope | c LPi3-4 slope | c LPi4-3 slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both inhibitory returns | 0.95772 | 122.0138 | -135.7159 | 81.3273 | -79.3772 |
| Inter-LPi only | 0.63619 | 21.2250 | -24.7734 | 15.0942 | -8.9934 |
| Axonal only | 0.38612 | 14.5196 | -22.5350 | 11.2763 | -4.0899 |
| Neither | 0.00000 | 8.2828 | -16.7360 | 10.0462 | 0.0000 |

All 18 VS, 119 LPi3-4 and 61 LPi4-3 cells have the conditional signs with both returns, in the opposite direction to the c block. Forward transmission alone leaves every LPi4-3 response to c at zero. Either return supplies the missing sign. The data therefore cannot select one of them by sign alone. With both returns the positive-vector upper bound is 0.97592 and the maximum absolute solve residual is 1.69e−13. The high slopes are derivatives at zero. They cannot be multiplied by a finite voltage to claim a physiological response. The radius is close to one, and altered tonic loads, terminal kinetics or a finite displacement could change the result.
