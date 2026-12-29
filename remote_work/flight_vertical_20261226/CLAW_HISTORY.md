# Can an angle-only signal recover the history of the tibia?

The [live diagnostic](../../simplified_flight/resident_pilot.py) can
inject a rectified increment at one right claw candidate. Its transfer
from knee angle to this increment is memoryless. Neural dynamics,
refractoriness and feedback in the full model do have memory. They
are not identified by the form of the increment.

[Mamiya et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481666/)
imaged the right T1 claw population in passive 18° steps at 240°/s
with 3 s holds in each direction. Figure 5D reports normalized
activity at the end of a hold for each preferred and opposite direction.
The authors used **actual tracked** angles with interpolation to a 5°
grid for averaging. Nominal stops alone cannot establish exact equality
of the two angle histories. The response is aggregated in each of the
two branches over ten flies. Repeated sweeps are not new animals.

## Choice of comparison

A nonzero loop can arise from the indicator itself. Before implementing
a history law for the receptor, bound the contribution of all earlier
activity after an identical hold. Take the nonnegative observer in
[Dallmann et al.](https://doi.org/10.1038/s41586-025-09554-2) with the
[authors' time constants](https://github.com/chrisjdallmann/feco-inhibition/blob/e1233f4a987c532c9f1ab42273af21a0a6a50393/code/utils/imaging_predict_gcamp.m).
They used the Mamiya recordings for calibration. This is a check of
the scope of a proposed observation equation on its calibration data,
not independent validation. The combined claw polynomial and its
10° change of coordinates across tracking rigs cannot be equated to
an individual branch or to activation in a single MaleCNS neuron.

Let the instantaneous signal entering a unit-area observer have
range R in units of the reported normalization. With a = 0.03 s and
b = 0.30 s its continuous double-exponential kernel integrates to

    T(d) = (b exp(−d/b) − a exp(−d/a)) / (b−a)

on the tail of ages d or more. If the last d seconds at the same
angle agree in drive, then |Δ| ≤ R T(d). This holds for arbitrary
earlier bounded signals, either direction of travel, and arbitrary
instantaneous angle tuning. For a time average use the first time
included in that average as d. With different recent drives bounded
by ε, the bound becomes R T(d) + ε (1−T(d)). The same argument
applies to a finite sampled kernel using its actual normalized
tail sum. Equality of recent drive is an explicit assumption.
Unmatched angles, interpolation, output nonlinearities, calcium
kinetics, peripheral memory and other neural dynamics are distinct
alternative explanations.

The qualitative hysteresis and a possible sign discrepancy between
D and E are already visible. Check the two directions separately
on the published grid. Preserve the ordinate convention as printed.
Compare E to both signs of the within-branch difference, using only
unambiguous trace regions. Retain unknown areas, including overlaps,
instead of fitting traces through them. Report conditional constraints
on the necessary prior range or observation timing. The calibration
does not supply a spike count, a missing contact or a motor command.
