# Direction-dependent mean voltage in the current graded circuit

## Question fixed before calculation

Complementary gratings in [Gruntman et al.](https://elifesciences.org/articles/50706#fig3)
sum to identical input in either direction. The phase-averaged voltage gap
vanishes in every affine system with a common initial state. Evaluate the
first nonlinear term allowed by the existing graded equations before
adding mechanisms. This separates sources on all connected rows at the
cost of omitting finite contrast and onset dynamics.

Use registered retinal elevation, identical small prepared R1–6 voltage
amplitude and the cardinal fundamental of 8 × 2.25 degrees at both 40 and
160 ms per step. Primary readout is the all-row mean coefficient of
steady PD minus ND voltage in T5c and T5d separately on each side.
Compare the sign with the positive measured group means, without assuming
a particular animal, side or subtype match. Report individual rows,
median, the same circuit with four LPi returns to T4/T5 held tonic and the
earlier 25 degree, 1 Hz condition as F1 reference. A conflict limits this
small-signal mechanism. Agreement can coexist with failure on the actual
square stimulus. No rescaling or fitting.

## Derivation

For prepared voltage u relative to rest the existing update gives end
voltage h(G)u + L(G)J − L(G0)J0, h=exp(−dt G), L the integral of exp(−sG)
from zero to dt, G summed conductance rate, J the rate weighted by reversal
minus rest. Passive decay multiplies end voltage by A the next tick. W,d
are the delayed and diagonal Jacobians in graded_equilibrium. With
z=exp(iωdt) use F=z^(−D)(1−p)(1−r)/((1−p/z)(1−r/z)). Prepared phasors
satisfy (z−d)U = FW U with prescribed receptor rows. End phasors are
zU/A. Only spatial input is conjugated to reverse motion.

For source activation S use actual distributions of offsets. First harmonic
of release is F S′ U. Extra mean before feedback is S″ |U|² / 4. Denote
their weighted rates by g,j and gc,jc respectively. Additional mean sources

1. L jc + L′ J0 gc from curvature of release
2. −dt h Re(g conj(U))/2 from voltage shunting
3. L′ Re(g conj(j))/2 + L″ J0 |g|²/4 from joint conductances.

Solve (I−d−W) against each source with zero mean at the retinal clamp.
This gives end voltage coefficients directly. The factors A cancel.
Each contribution includes propagation through the same circuit. A positive
comparison witness is required for the DC solve. Residual scales address
the assembled system only. Raw signs near zero carry no separate significance.
The calculation includes graded ancestors of the watched cells from the
full graph in the deterministic subthreshold regime. The clamp excludes
phototransduction. Spikes and the measured soma observer are outside scope.
