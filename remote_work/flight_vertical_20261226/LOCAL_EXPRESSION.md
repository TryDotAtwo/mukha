# Can a surviving local difference change a mushroom body output spike?

Use the two complete ambient records from [continuous vision](AMBIENT_LIVE_RESULT.md).
Both were recorded with induction off. The inputs to the two postsynaptic
cells are replayed as a controlled diagnostic. The stored pitch scores
are never used. Authenticate the original partition of selected contacts,
the matching CSR entries and their multiplicity. Use the previously
published signed point weight per contact and the artificial group's
normalized release on the selected fraction. This is a conditional
transplant of the release law, not the earlier all-positive substrate.
Exclude a target with graded coupling. Require exact static target
spikes before interpretation.

Compare the static, depletion-only and induction-enabled rows on the same
presynaptic trains. Read the modulator only from the recorded teacher
bodies. Their activity at ambient temperature need not encode reward.
Teacher spikes affect future exposure. The instantaneous event cannot
write its own eligibility and read it on that same update. The first
output spike difference marks the end of the common-prefix argument.
Later contrasts on a frozen input do not predict closed-loop behavior.

## Shared delay

Let d and a be the per-tick survival of the mark and resource deficit.
The artificial profile has 0 < a ≤ d < 1. During a delay without induction
the mark is at most M d^t, with M from the prior nonnegative exposure
bound. Consider two differently trained states with any initial resources
in [0,1] and the same binary presynaptic sequence throughout this delay.
No equality of teacher events or initial resources is required.
Write q for recovered resource, b for the shared spike and U for basal use.
The post-release resource is

    r = (1 − b U) q + b U q (1 − exp(−m)).

Both q(1−exp(−m)) terms lie in [0,M d^t], so their absolute difference
is at most M d^t. The difference of q is at most a times the preceding
resource difference. By convexity the new resource difference is bounded
by max(1,M) d^t. The normalized release b q exp(−m) therefore differs by
at most 2 max(1,M) d^t. Use one fewer decay update at the boundary.
This real-arithmetic bound holds for silent or spiking delays, conditional
on common presynaptic spikes. It does not bound divergence of ongoing
activity or of inputs to motor learning elsewhere.

## Readout

On the recorded clock bracket each selected normalized release independently
around the depletion-only replay at the previously specified absolute
resolution. Also check the entire [0,1] range. Include delays, refractory
losses, and signed weights before applying the two positive linear
filters. Up to the first differing threshold, resets and readiness are
identical. Thus agreement of both extremal spike trains certifies all
intermediate choices. A disagreement alone proves no acquisition.
The small bracket concerns a reference starting with full resource, as
in the quiet delay control. In an active delay the common resource level
may differ. An actual paired trajectory would need its own operating point.

## Result on both complete 25 °C records

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/52440956308) · [Measured spikes and bounds](../../reports/gamma1_expression.json) ·
[Replay](../../simplified_flight/local_expression.py)

The 1,692 edges contain 23,336 selected contacts. The two output bodies
are **MBON11**. The earlier MBON01 timing summary concerns a different cell
class. The static replay of each MBON11 matched its complete recorded
spike train. These bodies have no saved voltage monitor. Times are
absolute ticks at 0.1 ms. Column 1 is the first difference due to
depletion alone, column 2 the first additional difference due to induction.

| Pose | MBON11 | Teacher | Static / depletion / induction spikes | 1 | 2 |
|---|---|---|---|---:|---:|
| +12° | 10704 | 11900 | 69 / 60 / 28 | 1239 | 1319 |
| +12° | 11402 | 11327 | 76 / 71 / 59 | 1139 | 1276 |
| −12° | 10704 | 11900 | 69 / 60 / 32 | 1242 | 1365 |
| −12° | 11402 | 11327 | 77 / 71 / 60 | 1140 | 1275 |

Each PPL101 fired 68 times during 350 ms at ambient temperature in
each pose. The artificial rule changes output with no punishment.
A comparison to static contacts would conflate resource use with
induction. A comparison to depletion alone still does not identify
the component due to a heater schedule.

After at least 99,999 passive updates, M = 40,200 and 49 complete
mark time constants give a conservative real-valued difference below
1.079 × 10⁻¹⁶ normalized release, even allowing different initial
resources. The ±10⁻¹² envelope at the fully recovered operating point
preserved all four complete spike trains. The smallest tested threshold
margin was 0.0006387999 mV. The [0,1] positive control changed all
four trains. Thus this conditional readout has resolving power but
provides no support for local retention at the 10 s test.
Independent long-lived KC→MBON physiology and the local dopamine input
remain necessary. This result says nothing about storage in other cells.

## Can m still change release after ten seconds?

[Executable bound](../../simplified_flight/recall_release.py) ·
[Live emission](../../simplified_flight/live_gamma1.py) ·
[Results](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/342f3ba206bc0b7c8099b5ced2484b55f3c3e84f/flight/recall-expressibility-20261229)

Erase only m at recall from a common state, preserving resources,
queued releases, other cells and random streams. An intervention
at delay onset can change activity during the delay, a separate test.

Use the stored binary64 coefficients. For a positive recurrence
y′ ≤ a y + b from zero, verify a cap ≥ up(up(cap × a) + b), with up
taking the next float towards +∞. Apply this successively to x, c
and m with binary spikes, drive ≤ up(gain / step) and outward
bounds on the positive exposure terms. Geometric sums suggest caps.
The verified inequalities certify every history of the prescribed
local dynamics including recurrent spikes. Both groups give
x ≤ 200.500417, c ≤ 100.000001 and m ≤ 39999.992.

Enclose the decay upward at every update. Even reserving one for
the initial boundary, 99,999 updates give m ≤ 7.719e−18. For z ≥ 0,
1 − z ≤ exp(−z) ≤ 1. Half the gap to the binary64 predecessor of
one is 2⁻⁵⁴ ≈ 5.551e−17. From 96,054 passive updates on, the
exponential rounds to exactly one under rounding to nearest.
The [glibc 2.36 branch](https://github.com/bminor/glibc/blob/release/2.36/master/sysdeps/ieee754/dbl-64/e_exp.c#L96-L102)
also yields one at these small inputs in default rounding. The CPU
emitter returned identical releases and resources at the upper
endpoint. A positive control with m = 1 changed both groups' normalized
release by 0.631937 on the next event. This does not certify arbitrary
fast-math, CUDA, or foreign checkpoints.

Without further induction, m stays below the bound. Equal inputs
yield identical releases and resource updates. With common randomness
and identical other state, the two continuations cannot separate
through this use of m. A full late-fork run on this profile would
supply no additional evidence for that mechanism.

Use `python -m simplified_flight.recall_release`. On a molecular
`--probe-gamma1-mark keep|erase` restore the command also checks
the counterfactual next emission on copies. At [pulse end](FINITE_EXPOSURE.md)
(tick 1200), 770 of 1,692 such individual emissions changed, maximum
absolute difference 0.044522. Neither intervention changed the 101
pending releases or the non-mark state at the cut. The early effect
includes ambient activity. No test spikes were delivered to the fly.
