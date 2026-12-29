# Continuous molecular eyes, spatial APL and gamma1 in one physical loop

Use the same initial condition and split as the [point-APL study](GAMMA_SESSION.md).
Change only the APL transmission model. Recover the exact APL map from
[the preserved measurements](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/8b99173dfd7a5ae6eb0efc24a6c00242ef1958d5/flight/physiology-apl-20261226).
A route incident on either APL has a single spatial owner. Require source
coverage, no overlap with the molecular or selected-contact routes, no
direct point drives or emissions at the two spatial APL positions.

The public input `--induction-until` specifies the exclusive absolute
boundary of the last induction interval in the plant clock expressed
in neural ticks. It is independent of the saved checkpoint. The preceding
interval can release into the following interval. The session has no
applied heat. Keep the established lower muscle endpoint. No control
signal can enter from a replay. Use actual contact, photons and teacher
spikes. The [comparison](../../simplified_flight/combined_session_check.py)
uses archived events only after simulation.

Require a nonempty ordinary queue, both active arbors, nonzero
presynaptic releases, and an existing mark. Check passive decay at every
local pair and compare the entire suffix to a clean inference restart,
including molecular random state and body. Reuse the prior point-APL
induction prefix and its inference suffix as a separate control. An
effect on an ordinary downstream spike cannot precede the first source
spike into APL plus two deliveries and two voltage updates. Report any
earlier mismatch before attributing a change to APL. A single counterexample
to spatial equivalence does not estimate physiological inhibition.
The [fast-only response limitation](LOCAL_APL.md) and [paired response
boundary](PAIRED_RESPONSE.md) remain in force.

## First failure

The [original session](https://github.com/TryDotAtwo/mukha/actions/runs/52447135262)
failed before tick 1350. The [recovery](https://github.com/TryDotAtwo/mukha/actions/runs/52447995627)
read the original checkpoint at 1150. There were 1,616 point events, 349 nonzero
local entries, 1,840,752 and 1,937,682 nonzero entries in the two arbor rings,
and 1,441 positive marks. From 1150 up to 1200 the voltage, event, body and vehicle
arrays matched the uninterrupted inference suffix byte for byte. Local marks
matched 50 passive updates exactly. The terminal state remains unchecked.

The [first rejected arrival](../../reports/joint_first_arrival.json) at 1237
was Lawf2 35464 emitted at 1219, reaching registered receptors 46599 and
172641 with four and five contacts. The respective 1.1 and 1.375 are signed
point-model drives in mV. Feeding them to a molecular receptor as conductances,
as light or as imposed voltages has no dimensional justification. The guard
prevented this. The state after the exception is unusable. Recover the original
checkpoint, and justify any conversion and change in model identity.

Comparing to the archived point-APL condition before the rejected tick,
18,468 versus 10,462 events were recorded. The first non-APL difference is
cell 10423 at tick 973, later than the causal lower bound 926. No spike of
35464 was observed in the point-APL branch in that time horizon. These are
conditional responses. [Lawf2 recordings and ChAT labelling](https://faculty.washington.edu/tuthill/docs/tuthill_et_al_neuron_2014.pdf)
support a spiking cholinergic candidate. [Yuan et al.](https://doi.org/10.1111/jnc.15036)
report both ChAT and VGlut. Sign, gain and kinetics of the receptor contact
require independent evidence.
