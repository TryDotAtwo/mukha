# Direct drive into the bilateral DNa02 pair

[Inputs and replay](../../simplified_flight/dna02_inputs.py) ·
[Figure reader](../../simplified_flight/dna02_observer.py) ·
[Data](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/3f9fe5ef38ab9e20b7b85cbd7375010f02e2910a/flight/dna02-inputs-20261229)

## Signed input on two existing records

The [test specified before reading the results](VP2_MOTOR_ROUTE.md#next-discrimination-at-dna02)
uses every spike of each direct source from the same 350 ms records.
All four baseline spike trains are empty and reproduced. DNa02 was outside
the archived voltage monitor. The following minima are reconstructed from
the inputs and the point equation. Each cut freezes the other neurons.

| Pitch | DNa02 | Min mV | Original spikes | Cut both MBON32 | Cut GABA | Excitation only | Flip all Glu |
|---|---|---:|---:|---:|---:|---:|---:|
| −12° | R 10360 | −133.81 | 0 | 0 | 25 | 29 | 0 |
| −12° | L 523769 | −161.20 | 0 | 0 | 23 | 27 | 2 |
| +12° | R 10360 | −151.63 | 0 | 0 | 24 | 28 | 1 |
| +12° | L 523769 | −161.18 | 0 | 0 | 25 | 28 | 0 |

The frozen cholinergic input can recruit both cells. MBON32 alone
does not explain the silence. Two other GABA classes dominate by
absolute integral of their separate linear voltage contributions
in each history, PS059 and AOTU019. Removing GABA entirely would
also discard an independently studied visual channel.
[The object pursuit study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12212441/)
places AOTU019 upstream of contralateral DNa02. Neither reversal of all
glutamate nor removal of any named input is a change to the flight model.

## Independent observation

[Rayshubskiy et al., Fig. 5B](https://elifesciences.org/articles/102230/figures#fig5)
recorded DNa02 during unilateral optogenetic activation of heat sensors
on a walking preparation. Sides are relative to the recorded neuron.
The 500 ms grey band and the preceding equal span set the windows.
The artwork labels identify the two colours. At each x we enclose
the line thickness using control hulls for cubic turns, then integrate
the enclosing linear bounds. The 0 and 50 Hz tick thicknesses are
propagated too. Intervals below are rounded outwards.

| Stimulus | Before, Hz | During, Hz | Change, Hz |
|---|---:|---:|---:|
| Ipsilateral | 2.65–4.11 | 4.39–6.05 | 0.28–3.39 |
| Contralateral | 0.35–1.57 | 15.49–17.81 | 13.93–17.46 |

The contralateral minus ipsilateral change lies between 10.54 and 17.18 Hz
on the displayed smoothed means. These are geometric reading intervals.
Neither SEM nor independent animal variation is estimated. The two
baselines differ. Do not match this preparation's nonzero activity by
adding bias in the cockpit. Its temperature stimulus, behaviour, and
duration are different. No absolute firing target is transferred.

## Why test a whole family before choosing another profile

A voltage-independent inhibitory current can continue to hyperpolarize
a cell far below the reversal of the associated ion. For a passive
single compartment with nonnegative conductances, the lowest of the
initial voltage and active reversals bounds voltage from below.
This follows by evaluating the derivative at that boundary.

Use two explicit references. The nominal DNa02 bath contains
103 + 3 + 2×1.5 + 2×4 = 117 mM chloride, with 1 mM in the pipette
([methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12279373/)).
Evaluate ideal chloride equilibrium at the model's 25 °C.
The [Ceballos et al. MANC model](https://doi.org/10.1016/j.isci.2026.115624)
uses −60 mV for GABA and GluCl and 0 mV for nAChR. Actual dendritic
reversal, ionic activities, transport and conductance amplitudes in
DNa02 are not identified by either reference.

For a first spike, keep the original current at rest, timing and decay.
Allow any additional passive conductance. A comparison against the
positive part of the original voltage recurrence after each step can
exclude an entire class without choosing a reversal. Check the same
issue on recorded voltages in the motor and learning pathways. If the
bound still admits a spike, only then does evaluating a particular
conductance hypothesis on that input distinguish alternatives.

## A first-spike obstruction independent of passive shunting

[Implementation](../../simplified_flight/passive_current_comparison.py) ·
[Replays](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/1072bcd8f0d60da57aa93c1278faaf45a44c953e/flight/passive-comparison-20261229)

Let D be voltage relative to rest. Let g be the original signed trace
at the start of a tick. Between arrivals the proposed passive family has

    τm D′ = −(1 + q(t))D + g exp(−t/τs),    q(t) ≥ 0.

Time t here is measured from tick start. This includes positive passive
synaptic conductances normalized by leak when their total current
at rest matches the original waveform. It allows changing strengths
of extra shunts with zero current at rest. Other time constants, a
different resting drive, adaptation and changing upstream spikes fall
outside this family.

With U initially zero and A, B, C the point decay and coupling factors,
compute U⁺ = max(0, A U + C g), then g⁺ = B g + arrival.
Until the first spike, D ≤ U at each grid point. When D stays nonnegative,
removing q can only raise the solution. If it crosses up from below,
g is positive throughout that interval and the unshunted comparison
started at U ≥ 0 is already nonnegative at the crossing. Otherwise
a nonpositive terminal D is covered by the maximum with zero.
This induction uses the single exponential between arrivals.
Rectification is applied **only to the comparison**, never to a neuron.
The threshold test occurs on the grid and requires a strict excess.

| Body or group | Upper mV above rest at −12° | At +12° |
|---|---:|---:|
| DNa02 R | 11.367 | 4.481 |
| DNa02 L | 5.665 | 4.887 |
| Larger of the two AOTU025 bounds | 5.779 | 1.788 |
| Ti extensor 804257 | 1.523 | 2.601 |
| Ti extensor 815678 | 9.428 | 8.782 |
| Largest of four right Ti flexor bounds | 0.072 | 0.123 |
| Left Ti extensor 815344 | 4.881 | 3.009 |

The gap is 7 mV. A ceiling above it gives no evidence of a spike.
Among these motor cells only 815678 can respond in this class, and
the original emits three spikes at each pose. Three of the four
DNa02 comparisons and all four AOTU025 comparisons exclude firing.
This is a real-valued inequality evaluated in FP64. Reported maxima
are rounded for display. All 41 original spike trains per pose agreed,
and all 98,000 recorded voltages per pose matched on the 28 included
monitors. The monitor subset excludes the two reconstructed DNa02s.

The nominal chloride value is −122.35 mV. Only DNa02s crossed it,
for 264 and 1,632 samples at −12°, 551 and 1,466 samples at +12°
(R and L). The chloride comparison assumes ideal equilibration with
the solutions. It cannot recover the actual dendritic chloride level.

### Decision for the remaining case and the motor bottleneck

Enclose the remaining DNa02 first spike for 0 mV excitatory reversal and
inhibitory reversals from the nominal pipette calculation to −60 mV.
These two references define a sensitivity range only. For the separate
question of changed kinetics and strength at the terminals, transfer the
non-GF VNC equation and its table without fitting. Keep actual arrivals
and all contact multiplicities. The [author archive](https://github.com/pena-rodrigo/ceballos_et_al2026_iscience/tree/c8d36e2675de650f79b18b9f21e45a31d7328f91)
contains AppleDouble records for Python sources, so the unit of the
jump cannot be recovered from that code. Report the effect of one jump
per pair alongside per contact. For an optimistic bound, let each
excitatory contact contribute and remove inhibition. If even this
fails, another inhibitory fit cannot help for those arrivals. This
is a frozen-input test without Poisson background or a new network run.

## Which uncertainty changes the first event?

[First passage](../../simplified_flight/synaptic_first_passage.py) ·
[Refinement and bilateral inventory](../../simplified_flight/bilateral_first_passage.py) ·
[Measured bounds and input counts](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/c700c4a75ff04aac8a6630b50b9356eab135116b/flight/synaptic-passage-20261229)

The last admitted DNa02 R at −12° also stays silent for the entire
stated reversal interval. Its unreset peak is at most −46.298 mV
for a −45 mV threshold. For positive and absolute negative currents at
rest P,N in voltage units, q at the start of the step is
P/(Eexc−REST)+N/(REST−Einh). The extra attenuation in the integrating
factor on the initial voltage is exp(−Q), with
Q = q (1−B) τs/τm. The attenuation on the decaying input falls
between exp(−Q) and one. Interval propagation reverses the extrema for
negative terms. No monotone dependence of peak voltage on Einh is assumed.

For primary tibial cells we then changed membrane and synaptic dynamics
together. Non-GF parameters are 72 pF, 300 MΩ, −55 mV leak, −40 mV
threshold. ACh has 0.27 nS and 1.1 ms, GABA 0.8 nS and 5.4 ms,
GluCl 0.8 nS and 5 ms. The two inhibitory amplitudes are estimates
in the source paper. No weak connections are dropped, no inference of
exogenous Poisson drive is made and the existing delayed inputs are
used verbatim. Each calculation starts at rest. A silent result here
does not exclude longer routes or different afferent activity.

For the 10 primary flexor candidates, neither unit convention
can reach threshold in either record. Even the excitation-only
per-contact upper bound is at most −43.96 mV on the left and
−49.56 mV on the right. This tests every annotated primary candidate
regardless of motor identity. It cannot calibrate an actuator.

| Extensor | Point spikes at −12°, +12° | First event per contact | First event per pair | ACh-only per contact |
|---|---:|---|---|---|
| 804257 R | 0, 0 | excluded both | excluded both | excluded both |
| 815678 R | 3, 3 | excluded both | excluded both | required both |
| 815344 L | 0, 0 | excluded both | excluded both | required both |
| 800636 L | 7, 9 | required both | excluded both | required both |

These are results of three counterfactuals on the same input.
Assignment by soma side is provisional. Neither unit convention
fixes the missing drive to the flexors. In particular, switching
the right motor stage alone to the tabulated VNC model would lose
the active extensor at **both** angles. The whole network could
respond differently.

### Accuracy at the decision

Before the first spike the passive voltage stays between the lowest
and highest reversals. Excitatory conductance raises its derivative
and inhibitory conductance lowers it there. Bracket the flow on each
step by the two combinations of endpoint conductances. Each frozen
flow has an exact exponential update. Three comparisons straddled
threshold, all on right extensors.

Refine only undecided cases using x = ∫ G(t) dt / Cm, where G includes
leak, L is the step length in x, and r is the instantaneous equilibrium.
The drive contribution is ∫ exp(x−L) r(x) dx on [0,L]. Replacing r
by its exact average in x gives (1−exp(−L)) mean(r). The absolute
error is at most L (1−exp(−L)) range(r) / 4 by Cauchy–Schwarz and
the variance bound for bounded variables. The mean uses integrated
channel conductances. The range uses the same endpoint combinations.
This excludes all three remaining crossings. For 815678 at −12° the
initial voltage bound was −40.848 to −39.671 mV, and refinement lowers
the upper limit to −40.260 mV. These are analytic enclosures evaluated
with binary64 arithmetic. No post-spike rule is needed.

### Reproduction

Use the graph inputs and both sustained histories in [the route setup](VP2_MOTOR_ROUTE.md).
Use the bound PMC PDF from the observer source. The two evaluation
scripts reuse the preceding result to avoid redoing resolved rows.

```sh
python -m simplified_flight.dna02_observer PMC12279373.1.pdf dna02_observer.json
python -m simplified_flight.dna02_inputs resources optic dna02_inputs.json
python -m simplified_flight.passive_current_comparison resources optic passive_current.json
python -m simplified_flight.synaptic_first_passage resources optic synaptic_passage.json
python -m simplified_flight.bilateral_first_passage resources optic synaptic_passage.json bilateral_passage.json
```
