# Two physical frames through the molecular eye

Use the existing pitch bench at its two opposite tilts. Set the knee spring reference to zero and settle each body under its own gravity. Restore one neural, molecular and decoder state. Exclude direct point drive, thermal input, proprioceptive input, spatial APL, training and pilot access to telemetry. Contact sensing makes this a per-tick body loop. Preserve the six T1 tibia cells and decoder.

Use the [wide-field profile](FIELD_MOLECULAR.md). Absorption rates come exclusively from the eye images. Run the initial exposure and one returning exposure, the minimum to feed motion back. Require different images and absorption. Log each motor spike and both activations. Verify each applied control. Motion with zero activation is passive. This slice cannot evaluate later control or learning. See the distinct [latency observations](RESPONSE.md).

The common neural start aligns spontaneous proposals. Absorption and chemistry can consume different draws. The positive minus negative tilt voltage difference includes this noise. Delta columns hold the minimum, maximum and Euclidean norm in mV per tick. Posture contains tick, knee opening, stick angle, control and both activations. Vehicle contains tick, control applied, pitch and angular velocity. Angles except labeled initial degrees are radians.

## Outcome

[Run 52137125643](https://github.com/TryDotAtwo/mukha/actions/runs/52137125643/job/161217243811) used the per-tick pilot, 0.1 ms neural and body ticks, 5 ms vehicle steps and 20 ms frames. Both histories shared 1,801 spontaneous proposals. At −12° the eye populations absorbed 49,973 photons. At +12° they absorbed 50,210. Across both exposures 292 of 6,024 paired receptor rates differed. Every registered receptor was active. Values are from a single pair.

| Group | First nonzero tick | Largest absolute difference in mV | Peak tick |
| --- | ---: | ---: | ---: |
| R | 36 | 14.0802 | 364 |
| L1 | 54 | 0.898297 | 399 |
| L2 | 54 | 0.863871 | 399 |
| Mi1 | 73 | 1.15146 | 399 |
| Tm3 | 73 | 0.395213 | 399 |
| T4 | 102 | 0.00846106 | 399 |
| T5 | 103 | 0.00390373 | 399 |
| LLPC3 | 104 | 0.0017914 | 399 |
| VS | 142 | 0.00000437113 | 399 |
| motor | none | 0 | none |

The first index is a numerical observation. It does not define a detection threshold. Peaks at 399 are right-censored. Neither trajectory emitted any point spike. Both activation channels remained zero. The −12° stick drifted from 9.85 to 53.49 µrad, with peak absolute pitch control 0.00009912. The +12° stick stayed at zero. This is passive motion. Later responses remain unknown.

The camera origins are the historical body origins. These lie near one another in the source XML. Test fixed-pose light before moving the origins. The upstream graded T5 selection used the right-eye paths to VS 10112. Graded outputs cover a broader population. T4 requires spikes to affect VS in this profile. Hence the observed T4 and VS changes cannot be interpreted as T4 transmission. Compare bilateral coverage and a separate graded T4 intervention.

[Code](../../simplified_flight/cockpit_molecular.py) · [Archive](https://github.com/TryDotAtwo/mukha/releases/tag/visual-gain-20261227) · [Plot](https://github.com/TryDotAtwo/mukha/releases/download/visual-gain-20261227/response.png)
