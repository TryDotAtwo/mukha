# Foreleg recruitment under an identified posture intervention

## Prespecified observation

[Sapkal et al.](https://doi.org/10.1038/s41586-024-07854-7) provide a
left foreleg assay in intact adults. The reported direction is public.
The quantitative comparison is set after checking worksheet headers
and the [authors' analysis](https://github.com/bidaye-lab/Sapkal_et_al_2024/tree/9393c33bc573000a4446cfc7ae1eb41885773aab/Figure4/Muscle-Imaging/scripts).
No pilot trajectory is used to set the measurement.

Use [Source Data Fig. 4](https://pmc-oa-opendata.s3.amazonaws.com/PMC11446846.1/41586_2024_7854_MOESM19_ESM.xlsx).
The primary readout on sheet Figure 4k is the mean reported GCaMP6f
ΔF/F during the 1.6 s step minus its own mean in the full preceding
2 s. Use 50 Hz and the authors' stimulus frame convention. Use the
reported per-fly trace directly, without a second division by F0.
For each of the two clamped Fe–Ti postures subtract the corresponding
light-only control mean from the BRK mean. Compare these differences
for flexed minus extended. Record all four muscles, including the
unmapped accessory flexors. The primary prediction from the article
is a positive interaction in extensor and a negative interaction in
accessory flexor b. Use both as a check on mixing the components.

Report fly counts and mean ± SEM in each group. Local labels such
as Fly1 need not refer to the same specimen across groups. Do not
pair across sheets or postures. Also give the full sensitivity of each
contrast to deleting any one local fly per group, allowing each group
to omit none. This measures dependence on influential traces, without
a probability or a significance claim. Use Figure 4l as a different
imaging protocol. Only compare the direction of the BRK posture
contrast during that stimulus, since there is no matching control
on that sheet. Neither the preparations nor the optical scales are
assumed independent or interchangeable.

## Model question

Find BRK by published synonym in the actual graph. Compare membership
with the broader type. Inspect neural inputs for a static change of
left knee angle with fixed light, right leg and other sensory inputs.
Check which recorded muscle classes are assigned in the live motor
projection. If the available afferents cannot distinguish the postures,
identical BRK drive and neural state imply identical spiking under
common random inputs. A posture-independent excitation law and
observer would then predict a zero interaction at the output. This
is a conditional invariance test. A calcium interaction cannot locate
the effect at a receptor, central circuit, neuromuscular junction or
the muscle itself. Absolute BRK recruitment under the light pulse,
muscle force, the right leg, the individual twitch and voluntary
pitch control are outside this comparison. In particular the 150 Hz
in-silico drive in Figure 3 is not a measured BRK spike train.
