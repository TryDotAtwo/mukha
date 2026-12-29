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
