# What the present graded Tm path can and cannot produce

## Any retinal movie with fixed half-gray adaptation

This bound concerns the isolated equations in [path_trace](../../simplified_flight/retinal_vertical.py)
with the original leak, tonic subtraction and direct pathways. It applies
to the registered right-hand Tm populations and their specific clock.
No recurrence, extra point input, reset or camera-dependent gain is assumed.

For the [current stimulation rule](../../simplified_flight/resident_ort_pilot.py)
an RGB pixel in [0,1] and a frozen .5 background give a drive of at least
−.0125 mV per 0.1 ms tick. Bilinear interpolation uses nonnegative weights
of unit sum. Black everywhere realizes the lower endpoint for every ray at
the same time. With passive retention $d=\exp(-0.1/20)$, a receptor's
prepared voltage is increasing in every past input. The sigmoid,
release filter, delayed routing and receptor filter preserve pointwise
order. With a fixed tonic correction the post update at voltage $H$
is $H+(E-H)f-\mathrm{tonic}$, $f=1-\exp(-g\,dt)$.
It is increasing in $H$ and has derivative $E-H$ in $f$.

Histamine has $E=-80$ mV. A lamina state starts above that reversal
and remains above it, since its update mixes the prepared state with
the reversal and subtracts a negative tonic term. Consequently black
maximizes the L2/L3 response. Cholinergic delivery to Tm has $E=0$ mV,
and the same argument with the signs reversed keeps Tm below zero.
This second stage preserves the voltage order. Summation, averaging
and maximization on the same time grid preserve the inequality.
Missing columns held at adaptation do not exceed the all-black input.

The [saved black 160 ms step](tm_observations.json) is consequently an
upper envelope for **all** such movies on the first 100 ms, including
the 20 and 40 ms test exposures. The [values](tm_envelope.json) use
exactly the same end-of-tick observation grid as the recordings.
The largest population mean over those samples is not a bound on
individual cells. These are mathematical inequalities for the model,
with last digits of the tabulated values subject to floating-point error.
The recordings are somatic changes from the first photodiode-triggered
sample. Neither pre-exposure absolute voltage nor equality to synaptic
terminal voltage is known.

## Even allowing arbitrary upstream release

For a Tm target with $n$ registered contacts let $a=n\,r\,dt$,
$F=1-\exp(-a)$ and $F_0=1-\exp(-a/2)$. All arriving release fractions
lie in [0,1]. Starting from the adapted state, release and receptor
filters are convex updates and the total fraction is at most $F$.
For end-of-tick depolarization $u$ above −52 mV the maximal recursion is

$$u_{t+1}=d(1-F)u_t+52(F-F_0).$$

It bounds every upstream history by induction. Its limiting value
$B_n=52(F-F_0)/(1-d(1-F))$ is an upper bound at every tick. A reset
to rest cannot increase this nonnegative envelope. A distinct, stricter
condition holds for the ongoing **silent** branch. If the next prepared
sample also has to be silent, then $d u_t\leq 7$ mV. Thus the reported
post-step voltage cannot exceed $7/d$ above rest on that branch.
This last condition is not an upper bound on wet-lab membrane potentials
or an assertion about voltage in a spiking cell.

Compare the arithmetic mean of $B_n$ with the recorded peaks and report
the largest $B_n$ separately. Use only the L2/L3 contacts assigned in
this assay. The fraction of contact counts is not the fraction of current.
No additional contacts are turned into excitatory input.

## A separate recurrence challenge

A change in gain cannot give the missing negative lobe. Test if feedback
shared at L2 is enough to produce the different recorded late signs.
Use the published [Pang et al. Fig. 3B and Equations 1 and 2B](https://pmc.ncbi.nlm.nih.gov/articles/PMC11769683/)
values for L2, $\tau_v=13.1$ ms, $\tau_y=561$ ms, $w=12.7$ and $g=.169$.
Use the same $\tau_v$ with $w=0$ as control. For relative voltage $x$,
update toward $-w y$ and update $y$ toward $(1-g)x$ for positive $x$
or $g x$ otherwise. Each right-hand side uses the old state. Preserve
the current retinal drive, the delayed histamine conductance and every
downstream Tm owner. The measured parameterization used a different
input. This is a controlled transplant of kinetics, not a replication
of its absolute amplitudes or an identified feedback synapse.
Require agreement of all late mean signs in [200,280) ms for all three
durations and all four classes before relying on this shared intervention.
Require the separate L3 → Tm9 branch to stay unchanged to the archived
numerical tolerance. These records already informed the diagnosis.
Do not tune on them or open another condition to select a parameter.
