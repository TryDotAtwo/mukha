# A unit-preserving input diagnostic for molecular membranes

The [joint run](COMBINED_SESSION.md) stopped on delayed Lawf2 input.
The default continues to reject unmodelled point arrivals. The explicit
`--retinal-current slope` tests one current-source approximation. It retains
every signed point contact, its amplitude in the conditional point model
(including any silent unknown-transmitter class), the existing decay and
the emission queue. L2's separately owned graded conductance remains separate.

For a point drive g in mV the instantaneous contribution to dV/dt is
g/τm in mV/ms. A membrane of capacitance density C receives j/C. Matching
that one derivative gives j = C g / τm in µA/cm². C comes from the
[molecular equation](../../reference/absorbed_photons.py), τm from the
[point equation](../../simplified_flight/thermal_escape_replay.py).
A source emitted at t arrives at the end of t + delay. The receptor
uses the old g throughout its interval, then g becomes decay × g + arrivals.
No change to photon counts, ion channel gates, threshold or mechanical inputs.

This map preserves a term in the voltage equation. It does not identify a
conductance, a reversal, the gain of a real contact or neuron's impulse
response. The sign is inherited from the engineering hypothesis.
[ChAT labelling and spiking](https://faculty.washington.edu/tuthill/docs/tuthill_et_al_neuron_2014.pdf)
and [evidence for more than one marker](https://doi.org/10.1111/jnc.15036)
leave this open. The comparison that would distinguish the mechanisms
is a measured receptor current at distinct holding potentials with known
Lawf2 stimulation, control of parallel lamina inputs, and matched light.

## Continuation contract

Use only the authenticated checkpoint before the first rejected arrival.
The strict parent enforces zero point trace and zero accumulated drive at
every receptor at every completed tick. Thus the new contribution vanishes
identically on that prefix, including the state passed to the next tick.
Change only the configuration identity in a one-way archived conversion.
Keep the pending spikes. The ordinary loader rejects mismatched models.
At the first physical boundary after the first membrane response, save
again with live currents and all three queue classes, then restore into
the scalar executor. Check the complete state and arrays against the batched
run, all signed arrivals independently from original rows, the first membrane
responses against scalar equations with and without that input from the same
state, and passive marks against their original schedule. Do not use a
counterfactual membrane sample to steer a simulation.

## Measurements and discrepancy

The [two public invocations](https://github.com/TryDotAtwo/mukha/actions/runs/52449492732)
advanced the 1150 checkpoint to 1350 and separately restarted at 1250.
A [read-only comparison](https://github.com/TryDotAtwo/mukha/actions/runs/52449967169)
preserves the failed earlier-branch assertion. [Data](../../reports/retinal_slope.json).

Four arrivals came from three Lawf2 bodies. Cells 35464, 27339 and 27111
reached three receptors. At tick 1238 the first two input currents are
3.454 and 4.3175 pA by the transfer hypothesis. Their first additional
voltage steps relative to identical opening, gating and tonic state are
0.0054791 and 0.0068514 mV. All 332 nonzero input samples and all zero
samples matched reconstruction from the original incoming rows. First
active membrane samples agreed with direct scalar integration.
The split had three live receptor currents, 1,564 point entries,
373 nonzero gamma1 entries and 1,840,752 and 1,937,682 nonzero APL entries.
The last 100 ticks and final state matched byte for byte between batch
and a separate scalar process on this host, across 7 and 102 fields.
All marks followed passive decay.

**Different assertion, failed.** Comparing to the previously archived
strict branch before the first arrival, five opening angles of the right
knee differed, first at recorded body tick 1177 (2.059459358316341 versus
2.0594593583163414 rad). Maximum absolute difference 4.440892098500626e−16 rad.
The remaining recorded body variables, events, voltages and vehicle
samples matched exactly. The knee afferent is disabled and the difference
precedes the incoming current. Keep this mismatch visible. Do not claim
identity between runs on different hosts, calibrated physical input or
learned control from this observation.

## Localization of the earlier difference

A [100-tick mechanical replay](https://github.com/TryDotAtwo/mukha/actions/runs/52450597336)
from the stored body and plant state required no neural computation.
Every spike-to-excitation gain was at its declared lower endpoint of zero.
On identical landmark coordinates, contracting the multiply-adds in
the two length-three dot products reconstructed all 87 earlier samples.
Separate operations reconstructed all 100 later samples. Their five
disagreements occur exactly at 1177, 1183, 1188, 1205 and 1222.
This shows that observation arithmetic suffices to reproduce the discrepancy.
The historical CPU instruction sequence was not captured.

The [ordinary knee observation](../../simplified_flight/cockpit.py)
now specifies separately rounded products and sums in XYZ order. A
session with this afferent enabled binds that convention on restore.
The [physical regression](https://github.com/TryDotAtwo/mukha/actions/runs/52450839978)
matched all 100 later samples, the native integration state, plant and
all other readouts. [Arithmetic comparison](../../reports/knee_observer.json).
The numerical tolerance did not change. The earlier observation remains
recorded as different. Measured terminal equivalence applies to the
two continuations, separately from this observation.
