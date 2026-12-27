# Can intrinsic TRP openings excite the unstable recurrent relay?

[Previous calculation](EQUILIBRIUM.md) put a prescribed eigenmode into the voltage, filters and delayed history. [The local circuit](INTRINSIC_RETINA.md) produced a downstream response from a molecular transition. Neither shows what a molecular input actually does on the full signed graph.

Use the same 500 ms in the dark, starting at rest and retaining the exact five independent clocks. No current injection, no eigenvector initialization, no spatial APL and no induction. Other cells retain the existing hybrid approximation. The three graded L2 return pairs and all other graded pairs replace their point contributions exactly once. All remaining point pathways stay present with the declared transmitter model. A point arrival that the five molecular membranes cannot yet interpret stops that branch. Save its emitting time, edge and receiving time and only the valid prefix.

Compare all four archived fields of the local circuit sample by sample. Record all point emissions. At the end of the first tick on which either of the two archived recurrent blocks has changed voltage, fork a diagnostic. Keep the entire state and pending messages. In the second branch only, hold the five presynaptic outputs at rest for subsequent graded sampling, while the actual molecular reactions and voltage continue to evolve. This stops new afferent deviations without eliminating delayed inputs or the associated filters. Hold through the same end of the dark interval. Continued amplification far beyond the passive and filter transients in this branch would distinguish recurrent recruitment from a dependence on continuing input. It would not identify the exact unstable eigenvalue in the nonlinear response.

For each block report its Euclidean voltage norm and peak cell deviation in mV, starting at the first nonzero sample of that branch. Over each complete previously predicted period report RMS norm and the energy fraction on the plane spanned by the real and imaginary parts of the previously archived spatial mode. A spatial projection is descriptive and is not a left-eigenvector coefficient. A zero response on one side is possible given spatial locality. Do not change the seed, clocks or gain in response. If the dark branch completes, fork the original optical pulse and dark sham at 500 ms and compare with the projected L2 result. This single exposure is a mechanism test, not a biological sample.

## Observed result

[Run on the signed graph](https://github.com/TryDotAtwo/mukha/actions/runs/52132010374/job/161200847755) · [source](../../simplified_flight/intrinsic_full.py) · [archive](https://github.com/TryDotAtwo/mukha/releases/tag/dark-relay-20261227) · [plot](https://github.com/TryDotAtwo/mukha/releases/download/dark-relay-20261227/visual.png).

An earlier aggregation attempted to reshape two projection coordinates into a single scalar and stopped before saving arrays. The completed job computes the norm in the two-dimensional orthonormal basis first.

The owner used 167,216 cells, 25,587,572 directed pairs and 655,446 replaced graded pairs. The five receptor voltages, open counts, return conductances and L2 trace match the restricted calculation at every sampled time before and after the fork, in both light and sham. The response first appears in the 2,787-cell recurrent group at tick 310 on body 18136. The 2,816-cell group stays at rest. No optical absorption was requested before tick 5000.

| 0–500 ms in the model | RMS norm during first full period, mV | Seventh period, mV | Peak absolute change in any cell of active group, mV | Point emissions |
|---|---:|---:|---:|---:|
| Intrinsic molecular input | 0.008606 | 3.56439 | 3.15448 | 13 |
| Hold outgoing graded signals at rest from tick 311 | 0.00008947 | 0.11213 | 0.13156 | 0 |

The recorded 60.3 ms period is the earlier prediction and fixes the comparison window. After the hold, the last full window has about 1,253 times the first RMS norm, while no point neuron fired. The squared projection fraction of the held branch in that last window is only 0.00002689. This shows that recruitment can grow from an actual molecular disturbance with no continued sensory variation. Attributing most of its energy to the specific old spatial vector would be incorrect. The full state includes filters and history and its eigenvectors need not be orthogonal.

The first dark point event was at tick 4751 on body 27228. Over the next 42.3 ms from tick 5000, the L2 pulse-minus-sham difference starts at relative tick 76 and peaks in magnitude at 0.327474 mV. Both journals contain 67 events. The [archive job](https://github.com/TryDotAtwo/mukha/actions/runs/52132439623/job/161202214362) matched 66 events by (tick, body), including multiplicity. Both involve exactly the same 34 bodies. Body 512199 emits at tick 5419 with the pulse and 5420 in the sham. The earlier spike's point arrival at 5437 is beyond the last observed tick 5422. This limits only propagation by that event. Graded effects and later emissions are separate questions.

The [external electrical test](../../docs/TEMPORAL_TRANSFER.md) also rejects directly borrowing another model's absolute parameter scale. The normal task has no licensed change in gain from either result. The phase of the first divergent point event in this one trajectory is neither a flight result nor an experimental rate.
