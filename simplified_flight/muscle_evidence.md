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
