# Conditional transmission from VS 10112

Do the signed voltage contrasts of the recorded full graph survive a conditional graded VS to DNOVS2 link? Could a spike count conceal first-event timing differences? This is an isolated diagnostic. The original graph receives no feedback.

Use the [archived pitch experiment](https://huggingface.co/datasets/TryDotAtwo/mukha-flight-dual-20261226/tree/2f75000bb2293d3896626f5918affa4c0583d50d). Subtract the simultaneous stationary VS 10112 potential from each direction, separately for live and held additional T4d release. This is an offline contrast. A real controller cannot observe the counterfactual scene. Hold the last completed 1 ms sample as in the resident motion path. Repeat at 0.1 ms as a sampling sensitivity control. No current or future sample is available.

Reuse the previous 333-tick tonic period and transfer fraction 0.5 as primary. Check the original set of periods and fractions separately. These are model hypotheses. Zero visual input preserves each condition's tonic and passive loading. Include quiet and transfer-off controls. Advance the clock without resetting between windows.

In the original moving window count phases where the first unequal tick shows the positive stimulus leading its stationary control AND the negative stimulus lagging its own control. Claim phase independence only if this holds in every phase. Report how often directions have distinct timing at equal counts. Later windows are separate observations. A first difference within a later window need not be the first since the fork. Phases are not animals or independent trials.

In the primary condition calculate the full interval of tonic equilibria compatible with that same discrete baseline period. Up to the first different event, prepared voltage above reset at age j equals A(j) E + D(t). E is tonic equilibrium, A(j) = 1 − q^max(j−R,0), R is refractory length, D(t) is the filtered VS signal since the last eligible interval. For period P the tonic interval is (7/A(P), 7/A(P−1)]. Intersect the required spike or no-spike inequalities up to each horizon. Widths are geometric, with no probability interpretation. Cross-check membership against direct replay. This interval applies to the discretized recurrence.

A timing-only result requires observing the downstream delayed sum. If the joint criterion fails, do not tune gain to pass. Independent constraints on state and transfer are required for physiological inference.

Run `python -m simplified_flight.dnovs2_phase_replay` in a remote checkout with Python 3.11 and NumPy. The program reads the pinned HF archive. It saves JSON and [phase row, arm, relative tick] event triplets, zero-based. Phase row zero has age one. Interval arrays use [phase row, arm, lower or upper].