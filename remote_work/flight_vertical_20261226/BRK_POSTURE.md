# Foreleg recruitment under an identified posture intervention

## Prespecified observation

[Sapkal et al.](https://doi.org/10.1038/s41586-024-07854-7) provide an
immobilized adult preparation with only the left foreleg retained. The reported direction is public.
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

## Observations

[Measurement code](../../simplified_flight/brk_posture.py) ·
[Per-fly contrasts](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/6d0125106126fe75903130afbb6de266fe9aee38/flight/brk-posture-20261229)

The 1P analysis covers 8 and 9 local flies in the control groups
and 9 each in the BRK groups, with 100 pre and 80 light frames.
The 2P analysis covers 7 and 8 local flies, 12 pre and 12 light frames.
The [2P legend](https://github.com/bidaye-lab/Sapkal_et_al_2024/blob/9393c33bc573000a4446cfc7ae1eb41885773aab/Figure4/Muscle-Imaging/scripts/muscleImaging2P_paper.m#L173)
repeats b for the last curve. The worksheet labels and 1P channel
order agree on b and then a. The 1P script uses the 10th percentile
for F0. The 2P code uses a mean despite its percentile comment.
Absolute amplitudes are kept separate.

| Muscle | 1P adjusted flexed | 1P adjusted extended | Difference | Delete zero or one per group | 2P BRK difference |
|---|---:|---:|---:|---:|---:|
| Extensor | 1.025 | 0.020 | 1.005 | [0.784, 1.163] | 5.628 |
| Flexor | −0.182 | 0.116 | −0.299 | [−0.484, 0.009] | −0.249 |
| Accessory b | 0.061 | 0.823 | −0.762 | [−0.909, −0.623] | −6.399 |
| Accessory a | 0.631 | 0.596 | 0.035 | [−0.195, 0.192] | −2.856 |

Both specified signs survive deletion sensitivity and recur in
the second protocol. A single common posture multiplier on positive
muscle responses cannot account for their opposite ordering.

All six labelled BRK cells are present. T1 has 14973 and 14113,
T2 has 17510 and 16542, A1 has 523843 and 14863 (left then right).
Selecting AN19A018 would include six other cells. The current
[resident pilot](../../simplified_flight/resident_pilot.py) offers
a right knee diagnostic only. With other inputs fixed, it has no
neural signal of a clamped left knee. The left extensor receives
800636 and 815344. Under the nerve projection the five primary
flexor candidates lack curated groups and the ten accessory
candidates have no distinct actuators for a and b. The
[FlyMimic XML](https://github.com/gizemozd/FlyMimic/blob/9ea1131626cd76f7203b74076ef8f0e9cab30bef/flymimic/assets/models/best_combined_cvt3.xml#L504-L542)
models a primary flexor. The accessory trochanter actuator belongs
to a different joint. No response was converted into force.

Run `python -m simplified_flight.brk_posture SOURCE_FIG4.xlsx INPUTS`
with the original workbook and staged graph.

## Can the physical cockpit supply the same postures?

[Compiled hinge analysis](../../simplified_flight/knee_geometry.py) ·
[Trajectories and extrema](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/31b260658ff9092942456b1a3299017e76f87120/flight/knee-geometry-20261229)

The molecular command records the angle at the tibia origin from the
femur origin to the first tarsus origin on both sides. The appended
`left_opening_rad` array uses the same post-step ticks as `body[:,1]`
on the right. The left joint coordinate is distinct and increases
with flexion. The pose readout is available before the next sensory
step. It does not inject any current.

For unit proximal and distal directions p, v at q₀ and hinge n, write
A = (p·n)(v·n), B = p·v − A and C = p·(n×v).
The cosine of the opening at q₀+u is A + B cos(u) + C sin(u).
With a hinge through the landmark and fixed distal origin in tibial
coordinates, evaluating the endpoints and all atan2(C,B)+kπ in
range gives the complete nominal interval. Projecting onto the
hinge plane removes A and divides the rest by hypot(B,C).

Both sides give **41.45–154.13°** in space and **40.80–156.72°**
in the hinge plane. Either convention includes 123–147° and excludes
10–27° within the specified joint range. The physical limits are soft.
The [muscle imaging preparation](https://doi.org/10.1038/s41586-024-07854-7)
does not provide a calibrated view of the clamped leg with these
landmarks. Its approximate ranges cannot be transferred directly.
The numerical gap is conditional on the observation convention.
Do not relabel the nearest limit or change a joint stop to pass the test.

Run `python -m simplified_flight.knee_geometry INPUTS CONTINUOUS`
with the [finite-exposure continuation](FINITE_EXPOSURE.md).
During ticks 1200–1250 the left opening stayed at 118.376–118.378°.
Maximum discrepancy from the analytic angle on either side was
4.45 × 10⁻¹⁶ rad or less. All 50 saved post-step observations
(six existing fields) agreed bytewise and the final body state
matched under zero muscle excitation. This reuses the recorded
physical interval only. The next quantitative clamped-posture
comparison needs calibrated joint landmarks from the experiment
or independent measurements in an overlapping range.
