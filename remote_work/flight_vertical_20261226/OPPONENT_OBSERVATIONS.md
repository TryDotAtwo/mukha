# Vertical motion intervention

Use the original source ZIP of [Ammer et al. Fig. 2](https://doi.org/10.1038/s41593-023-01443-z) from [PMC](https://pmc-oa-opendata.s3.amazonaws.com/PMC10620086.1/41593_2023_1443_MOESM6_ESM.zip). Read only the deposited NPY arrays. Use the ArcLight voltage signal in source units as plotted by the authors. No conversion to millivolts, calcium, contact gain or release probability. Up and down are directions 2 and 6, respectively. Use Python slice [38:51] in each trace before taking group means. The stimulus is a moving full-contrast sine grating with 30° period, one cycle per second. A common displacement of plotted traces is irrelevant to this readout.

The public group directions are known. Expected blocked minus control for upward motion is positive in VS, negative in LPi3-4 and positive in LPi4-3. Downward motion should retain a positive VS response. Report it separately. Compare all eight named blocked LPi3-4 files and the complete range over each possible set of seven because the caption says seven. No selection by fit. Source columns and files do not imply independent animals. Individual SD and averages are descriptive.

This distinguishes a missing path to LPi4-3 even if VS already has the correct sign. A model driven by prescribed c/d transmitter changes checks a conditional circuit property only. Full sensory transfer has to produce these responses using a grating. Simultaneous blockade of T4c and T5c cannot distinguish T4 from T5. A separate intervention for that question is [Maisak et al. Fig. 4](https://edoc.ub.uni-muenchen.de/24916/1/Maisak_Matthew.pdf#page=37).

## Data

[Run 52138726544](https://github.com/TryDotAtwo/mukha/actions/runs/52138726544/job/161222365944) opened the 753,266-byte Fig. 2 source ZIP. SHA-256 was `28ed23cf99ece131164f5c02138dbf1f6ef1f7352c305819fb689f06236c8ea0`.

| Population | Control, blocked counts | Up control | Up blocked | Difference | Down control | Down blocked |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| VS | 6,7 | −0.04346 | +0.01286 | +0.05632 | +0.08056 | +0.06470 |
| LPi3-4 | 6,8 | +0.05980 | −0.00444 | −0.06424 | −0.03837 | −0.03944 |
| LPi4-3 | 7,7 | −0.04610 | +0.00282 | +0.04892 | +0.05836 | +0.05712 |

In LPi3-4 the up difference ranged from −0.06602 to −0.06113 when one blocked file was omitted. The downward difference crossed zero across omissions. The upward signs and retained downward VS sign are usable qualitative controls. No inter-animal inference or claim about optical calibration follows from the file counts.
