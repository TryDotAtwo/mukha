# Muscle activation dynamics and calibration boundary

The [source XML](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml#L528-L542)
overrides the default time constants. The [MuJoCo RHS](https://github.com/google-deepmind/mujoco/blob/3.14.0/src/engine/engine_util_misc.c#L1174-L1191)
uses s(a) = 0.5 + 1.5 a. For activation a and excitation u, a rises at
(u−a)/(τr s(a)) and falls at (u−a)s(a)/τf. At the flight clock the
native Euler derivative at rest can extrapolate past a constant input.

## Choice and prediction

Preserve the historical integrator for reproducibility. Add the explicit
held mode on the ordinary body path, including initial relaxation.
Keep force evaluation on the old state, passive forces, body integration
and contact timing. Solve only the activation update over a tick of held
excitation. The scalar solution is monotone and cannot cross u. Its
rising and falling solutions are derived in [held_muscles.py](held_muscles.py).
It requires ordinary hard switching and the pinned beginning-of-tick
activation convention. It does not establish convergence of the
remaining rigid-body or contact equations.

Before using any signal from the flight trials, compare the default
and held modes at **zero pitch** with one legacy excitation step and
one release. Predict native overshoot from rest and no overshoot in the
held calculation. Use the same XML, an independent variable-step solve
of the engine's own derivative, and two half steps as numerical
references. Report the active component of actuator force at fixed
length and zero velocity separately from the passive component.
Check continuation from the excited state. These controls cannot
measure an elementary twitch in an animal or determine which motor
neuron supplies a given muscle.

## Result at the actuator

[The run](https://github.com/TryDotAtwo/mukha/actions/runs/52429061531)
confirmed the overshoot. The same legacy command 0.35 at the XML minimum
0.0001 produced 0.6996901 with Euler and 0.2598042 under held input.
The latter agreed with an independent solution of the engine RHS to
6.9e-12. Two half steps and restoration from the active state reproduced
the held result. The [numeric observations](../reports/foreleg_activation_integration.json)
show the extension actuator's active force changing from −212.39 to
−78.86 in model units at this pose. This difference alone precludes
reusing the old numerical force as a biological calibration.

[FlyMimic](https://arxiv.org/html/2509.06426v1#S3.SS4) supplies continuous
control and muscle dynamics. The [Azevedo measurements](https://elifesciences.org/articles/56754#fig4)
are flexor responses at a mechanical probe. The [probe dynamics](https://elifesciences.org/articles/56754#fig1s2)
obey F = m x'' + c x' + k x at fixed base, with k = 0.2234 N/m.
This cannot be substituted for the [other apparatus](https://github.com/tony-azevedo/FlyLearning/blob/144bb56fbba3a40521b332646930a808ff3d44c8/mapd/kinematics.py#L27-L32)
at 0.0829 N/m. Force in a tendon further requires the line of action,
moment arm, load and the contribution of the other muscles.
