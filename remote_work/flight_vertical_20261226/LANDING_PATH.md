# Where do the thermal motor events get their inputs?

The [first-event reconstruction](TRANSFER.md) shows IN12A001 and DNb05
converging on an extensor. The anatomical question is whether the
landing ensemble has a separate visual route that would bypass the
[passive gap boundary](GAP.md). The [landing ensemble preprint](https://www.biorxiv.org/content/10.64898/2025.12.13.693955v1)
motivates DNp07, DNp10, DNp47, DNg79, DNb05, LPLC4, LLPC2/3 and
PS058. Also report the LPLC3 neighbor. These are labels to test
against MaleCNS. Matching a name alone cannot transfer a synaptic
parameter or the behavioral flight state.

Report all direct inputs, the two-step overlap with the visual populations
already evaluated and the activity in the continuing thermal histories.
Use exact type names. Report the FlyWire crosswalk separately. For each
tracked descending, relay and motor cell reconstruct the first point
threshold or maximum from all recorded inputs. A synapse from a source
with no spike cannot supply a point current. Attributing the threshold
to the listed direct inputs does not by itself decide the effect of
cutting a source in the recurrent network. This is an inspection of
stored events, with no input injected into any visual or motor relay.

## Existing event histories

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/51997501214)
· [source](../../simplified_flight/landing_event_trace.py).

The graph has 97 LPLC4, 250 LLPC2, 219 LLPC3 and no LPLC3 with that
exact label. The same 97 LPLC4 send 4,712 contacts to DNb05 and LLPC2
send 1,805. There are no spikes on these three visual types in either
continued thermal condition or sign scenario. Both DNb05 cells do spike.
At the first spike of 10065 under heat, the input from VP2_l2PN
contributes +2.676 mV and lLN2X04 contributes +2.253 mV. The first
spike of 10118 has +2.607 mV from VP2_adPN and +2.547 mV from VP2_l2PN.
These are antenna-driven responses. During the early warm extensor event
the IN12A001 class contributes +9.292 mV and DNb05 +3.946 mV before
balancing inhibition. No steering command can be attributed to vision
on this basis.

## Prospective graded test

Use all already modeled Tm, T5 and LPi34 sources projecting onto any
of those visual types. Move each contact once to an operator of the
source class, preserving all other pairs. Require the original chemical
consensus to agree with the candidate transmitter. Use the same Tm
release profile as for T5 input and the same T5 and LPi34 profiles as
for VS. [Tm phenotypes](https://pmc.ncbi.nlm.nih.gov/articles/PMC4031294/)
motivate testing a cholinergic route, with receptor uncertainty at
the projection cells. These are uncalibrated receptor hypotheses. The
[active-background rule](ACTIVE.md) stops the comparison at the first
different event. Measure voltage contrasts and spike transmission
separately. Do not choose the route or conductance by a successful
mechanical output.

## Result at projection cells

[Workers](https://github.com/TryDotAtwo/mukha/actions/runs/51997818487)
· [source](../../simplified_flight/active_vs_transfer.py)

All 1,785 candidate Tm, 4,341 candidate T5 and 1,172 LPi34 transfers
have compatible source labels. Both movies change 36 LLPC2, 55 LLPC3
and 14 LPLC4 membrane traces against the neutral scene. No first
changed spike occurred in the 12 comparisons. The two terminal voltage
histories and visual series remain conditional on the named kinetic
model, the physical exposures and the extracellular heat hypothesis.

## Physical short-loop protocol

Four independent remote workers cover the existing two sign scenarios
crossed with heat and sham. Both historic ±12° starts use identical
zero spring reference. Freeze one physically rendered image pair at the
upright pose before tilting. Use [the physical loop](../../simplified_flight/embodied.py)
with a 20 ms eye sample, actual FlyMimic contact, 0.1 ms neural update
and 5 ms pitch step. The only neural drives are the registered R1–6
contrast and the thermal afferents. The latter change to 30 °C after
70 ms for heat, or remain at 25 °C for sham. The heat is imposed at an
absolute time. There is no training, no free-flight throttle, no
neck assistance and no compensating current on a central neuron.

Simulate all point equations and graded owners from rest with fresh
events and no replay input. Stop at the last whole step of the mechanical
control (175 ms). Compare to recorded ocular-clamp events, unmodified
non-graded traces before any different spike, and the contact response
for the same start. The previous neutral comparison confirms unchanged
events for every controlled history. If an event differs, report it
before claiming attribution. A signal that never affects a spike cannot
drive the current twitch decoder. Visual detection and contact, without
acquisition and unreinforced retention, cannot pass the flight lesson.
