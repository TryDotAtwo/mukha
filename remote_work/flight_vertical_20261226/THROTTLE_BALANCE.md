# Unloaded throttle under a change of attitude

The [earlier pad test](PAD.md) studied a relaxed upright reference and
changed the direction of contact. In the [molecular session](../../simplified_flight/molecular_session.py)
the longitudinal slider is mounted before a passive settling period
under the actual bench attitude. The unforced equilibrium displacement
of a single translating mass in a uniform effective field is

    x − x₀ = m (a · axis) / k.

In model units m = 0.001, k = 0.5. The longitudinal projection at
pitch θ is 1625 sin θ mm/s² at rest on the bench. Thus ±12° gives
±0.676 mm before limits, beyond the positive 0.30 mm and negative
0.05 mm travel. This predicts stop loading without any neural drive
or contact. The pitch bench has constant thrust. The actual rocket
uses the measured throttle, so this could counterfeit a command. The
arm can also transfer a load via contact. Test those causes separately.

## Mechanical alternative and test

Use a passive opposed rack as a separate equipment choice. This is
an ideal one-to-one transmission, with the same moving mass split
equally on two racks with positions +x and −x. The second rack is
inside the instrument and inaccessible to the leg. The generalized
mass remains m. Uniform translational body forces cancel identically.
Contact still does virtual work F dx. In the single-coordinate reduction,
[MuJoCo gravcomp = 1](https://mujoco.readthedocs.io/en/3.4.0/XMLreference.html#body-gravcomp)
on the moving body removes exactly the gravity term of the lumped
mass. No energy, torque, sensor or controller is added to the generalized
equation. There is no dependence on the desired command. The ideal
linkage neglects backlash, extra gear inertia and nonuniform fields.
Keep the original slider, spring, damping, stops, gap, activation and
clock unchanged for historical runs.

Use the actual held-muscle preparation at both pitch signs. Disable
only the left contact for the unloaded test. Compare the original
and opposed slider. Require both a nonzero unloaded effect in the
original and a stationary neutral slider after balancing. Then check
the contact-enabled preparations for actual displacement and force.
A remaining push by a passive leg is still a passive input. Separately
reuse the existing physical extensor pulse and contact cut at upright
to test that the opposed slider can still actuate the rocket, including
a restore during motion. No new neural computation or change of the
flight objective is needed for this distinction.
