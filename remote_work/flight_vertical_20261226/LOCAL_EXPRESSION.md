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
