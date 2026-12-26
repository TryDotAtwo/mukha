# What can an external type label say about the first disputed currents?

The [first pulse differences](PULSE.md) identify lLN2F_a as a source
class whose effect should be checked. The experimental driver for the
Full cells in [Barth-Maron et al.](https://pubmed.ncbi.nlm.nih.gov/37967554/)
addresses LN2F_b. The [transmitter staining in Fig. 2](https://doi.org/10.1152/jn.00571.2025)
is also for the b subtype. The two labels are distinct.
The [female FlyWire type page](https://reiserlab.org/celltype-explorer-drosophila-female-adult-fly-brain/types/lLN2F_a.html)
shows GABA with only 36.5% displayed confidence. A pooled label can hide
disagreement. Inspect the individual rows before deciding whether to
transport a sign.

Use every exact MaleCNS flywireType ↔ FlyWire cell_type match from the
[pinned author table](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files).
The [column guide](https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/README.md)
defines top_nt as a classifier estimate. Do not weight by classifier
confidence or select a cutoff from neural activity.

Use an external chemical identity as a conditional proposal only if
all its rows predict the same named transmitter, the male consensus
is unclear, and any specific male marker and individual prediction
are compatible. Report the number of matching or discordant consensus
calls at known cells and types. These are two connectomes and potentially
related classifiers, with multiple cells per type. Concordance cannot
validate a receptor or provide independent animal replication. Report
how many of the previous ambiguous spikers and first differing sources
are covered. Leave every unresolved sign explicit. No simulated events
or foreground task performance enter the assignment.


## Measured crosswalk and conditional input

[Source](../../simplified_flight/thermal_type_evidence.py) · [run](https://github.com/TryDotAtwo/mukha/actions/runs/51993973131)

There are 139,248 individual rows in the external table. Where a
unanimous type prediction can be compared with known male calls, 60,267
of 63,559 cells agree and 6,347 of 6,505 types have no discordant
male consensus. Of the 3,142 unclear male labels there are 400 conditional
proposals, 834 mixed or unknown types, 1,544 absent mappings, 138 conflicts
and 226 without exact matches. Of the 58 previously active ambiguous
cells, 36 have proposals. All four female lLN2F_a rows predict GABA
with top scores of just 0.3305–0.3577. Both 10456 and 10096 qualify.
The low individual scores and conflicting calls at other types warrant
explicit uncertainty.

### Test before examining longer responses

Apply all 400 conditional proposals to the historical signed point
profile. Compare both uniform assignments of the remaining unclear
sources. These scenarios do not bound every mixed assignment.
Use the original quiet 70 ms parent and both bilateral heating and
sham at the original temperatures. At the end of the first 20 ms
fork each state including pending events. Continue the applied drive
in one fork and remove *all* external kicks in the other. Observe until
one isolated interspike interval of the slowest ambient channel after
the switch from the common parent. This is long enough to see each
source's isolated baseline period, with no assumption of stationarity.
Compare both PPL101, the complete right tibial panel and the recorded
candidate chain. Activity in the withdrawn arm measures persistence
under the equations, including any pending arrivals. It cannot establish
memory. No visual stimulus, induction, imposed interneuron events or
mechanical controller. Check the compiled backend at the archived
active 20 ms window against sparse events and monitored state before
using it. The full anatomical input here has point kinetics throughout.

## Withdrawal result

[Consumer](../../simplified_flight/thermal_withdrawal.py) · [run](https://github.com/TryDotAtwo/mukha/actions/runs/51994756396)

The compiled path reproduced all 1,880 archived spikes and the two
state traces at 66 bodies byte for byte. The new observations span
[700,1781), with the drive removed in the withdrawal arms from 900.
The two assignments took 1.21 s and 1.08 s on the hosted CPU excluding
load and compilation. They cover different neural trajectories.

| Remaining signs | Arm | First 20 ms | Later spikes | Last tick | PPL101, 11900 / 11327 | 815678 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| + | Sham | 18 | 32,323 | 1780 | 17 / 17 | 0 |
| + | Heat | 104 | 43,133 | 1780 | 22 / 22 | 1 |
| + | Sham then off | 18 | 176 | 1198 | 0 / 0 | 0 |
| + | Heat then off | 104 | 41,917 | 1780 | 22 / 22 | 1 |
| − | Sham | 18 | 15,420 | 1780 | 7 / 8 | 1 |
| − | Heat | 104 | 19,444 | 1780 | 8 / 9 | 0 |
| − | Sham then off | 18 | 175 | 1201 | 0 / 0 | 0 |
| − | Heat then off | 104 | 19,348 | 1780 | 8 / 9 | 0 |

Fifteen other right tibial candidates were silent. An elevated spike
count on both PPL101 through the same absolute deadline can result
from earlier recruitment. The motor contrast even changes direction.
For the saved events, align at the first right and first left VP2
spikes separately, truncate each pair to its common observed duration
and count again. No alignment from the outcome. Also reconstruct the
two PPL101 and every activated tibial cell from their original inputs
including reset, spike rejection and queue timing. Report conditional
incoming contributions at first spike or subthreshold maximum.

## Counts at equal source age

[Code](../../simplified_flight/thermal_event_clock.py) · [run](https://github.com/TryDotAtwo/mukha/actions/runs/51995123915) · [archive](https://github.com/TryDotAtwo/mukha/releases/tag/thermal-clock-20261226)

The right VP2 onset advances from 789 to 713 under heat, the first
left VP2 onset from 934 to 755. Truncating to the shorter observed
duration after each landmark gives the following counts. Each pair
uses heat minus sham, in spikes.

| Unclear | Landmark | Length (ms) | 11900 | 11327 | 815678 |
| --- | --- | ---: | ---: | ---: | ---: |
| + | External switch | 108.1 | +5 | +5 | +1 |
| + | First right | 99.2 | +3 | +3 | +1 |
| + | First left | 84.7 | 0 | 0 | +1 |
| − | External switch | 108.1 | +1 | +1 | −1 |
| − | First right | 99.2 | 0 | 0 | −1 |
| − | First left | 84.7 | −1 | −1 | −1 |

A larger spike count in the available time cannot establish increased
teacher drive at matched age. The full network is not a simple translation
either. The right-aligned spike sets first disagree 42 ticks later in
the left antenna. That already changes the input composition.

First spikes on 11900 and 11327 in both sign scenarios receive leading
positive contributions from KCγ-m, with opposing instantaneous APL
contributions under this point model. The strongest two positive motor
contributions at first spike or subthreshold peak in all four cases are
800073 (IN12A001) and 10065 (DNb05). Under plus, warm 815678 crosses
at tick 1239 by about 0.00639 mV. Under minus, sham crosses at 1585
by 0.05954 mV. Reconstructing each target separately from recorded
presynaptic events reproduces every target spike. These conditional
contributions do not establish a causal synapse or learning site.

The next test sends these recorded motor events, including the silent
cases, through the unmodified twitch decoder and physical stick. Use
one passive spring reference independent of attitude. The observation
ends at the last complete mechanical step in the recorded interval.
