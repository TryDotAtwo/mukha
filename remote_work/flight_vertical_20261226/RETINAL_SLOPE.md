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
