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
