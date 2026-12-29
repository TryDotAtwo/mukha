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

## Measured effect of assembly

[Test and actual preparation](../../simplified_flight/throttle_balance.py) ·
[Results, including physical commands](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/1e621f81434e19a48f838ec84ba34b945285e30a/flight/throttle-balance-20261229)

The calculation predicted that both stops would be reached on the old
slider. The initial preparation of the ordinary molecular pitch rig
confirmed this with the pad contact disabled. With contact enabled
the positive attitude commanded **full throttle** despite zero foot
contacts with this pad throughout the 0.5 s settling period. At
negative pitch the stop was reached with a zero clipped command.
The soft limits can admit further travel. The fixed-thrust pitch bench
ignores throttle. A freely moving rocket would receive the clipped value.

| Pitch | Interface | Original displacement, mm | Opposed displacement, mm | Original stop ticks | Opposed stop ticks |
|---|---|---:|---:|---:|---:|
| −12° | Cut | −0.056195 | 0 | 4826 | 0 |
| +12° | Cut | +0.303720 | 0 | 4554 | 0 |
| −12° | Contact | −0.056168 | 0 | 4773 | 0 |
| +12° | Contact | +0.303720 | +0.002958 | 4554 | 0 |

The reduced balanced slider remained exactly at zero for every unloaded
sample. With a leg present, the positive preparation included 79 contact
samples, with peak normal force 0.10956 in model units. The resulting
0.986% command was passive, so any flight claim still needs the passive
control. The measured pitch command at the end of the mount was about
−0.02173 and +0.04201 across the two attitudes even with no neural events.

The separate historical upright [wiring fixture](../../simplified_flight/cockpit_check.py)
uses the original leg and a prescribed left extensor pulse. On the real
plant the opposed slider reached a sampled command of 0.729771 with
peak thrust 2098.57 N. With the contact cut both remained exactly zero.
The last ten vehicle steps agreed across the mid-pulse restore. This
fixture tests transmission through contact with a fixed input. It
cannot support an acquired action or a claim of launch.

The option `--throttle-balance opposed` is available on
[pitch_session](../../simplified_flight/pitch_session.py) for point
and molecular vision, and on [rocket_session](../../simplified_flight/rocket_session.py)
for the historical ground diagnostic. The balanced XML changes cockpit
identity and prevents an unbalanced checkpoint being treated as balanced.
Default `single` preserves the old XML. No long brain trajectory was
run for a mechanical change. To reproduce the measured scope on a worker
with the staged FlyMimic assets, run

```sh
python -m simplified_flight.throttle_balance resources throttle_balance.json -12 12
```
