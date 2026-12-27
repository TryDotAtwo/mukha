# Forward check on the archived wild-type R1–R6 response means

## Decision before opening WTVol.mat

Use [Li et al., Figs. 2 and 4](https://eprints.whiterose.ac.uk/id/eprint/146925/7/Li%20et%20al%20%28JNS%20accepted%2031%20May%202019%29.pdf) and the [pinned author release](https://github.com/JuusolaLab/SK_Slo_Paper/tree/a207530b6ad7377d63a779f2842ffce7f6f1c5c4). The authors report selected intracellular recordings, adult females, stimulus centered on the field. Means were from repeated naturalistic light patterns, with adaptation trials excluded. The MAT file contains selected response averages. Column identities are not confirmed animal IDs. The other input is a computed light-induced current (LIC), not independent measurement of retinal illumination or of synaptic feedback.

[Window and units](https://github.com/JuusolaLab/SK_Slo_Paper/blob/a207530b6ad7377d63a779f2842ffce7f6f1c5c4/DynamicClamp_Isyn_NoCl.m#L47-L90) and [sampling semantics](https://github.com/JuusolaLab/SK_Slo_Paper/blob/a207530b6ad7377d63a779f2842ffce7f6f1c5c4/DynamicClampGoodIter.m#L90-L145) come from the authors. Use the first 980 samples of each WT column and the last 980 of the row mean of NS_xf_BG105_MacroC. The current is supplied in pA, converted by the authors to nA by multiplication by 0.001. Here divide pA by 15.7 to obtain current density. Sample Vm before application, times 0–979 ms, hold the current constant each 1 ms. The last sample of injected current cannot affect an earlier sample of Vm. Do not select lags, omit cells, rescale peaks or inject inferred residuals. Use recorded voltage only after generating every model output. Publish simulation arrays and summary errors only.

Use the same VisTrans membrane for the whole comparison, with no external input except this current and one of three prior backgrounds. Isolated equilibrium is the negative control. For the other two, fix resting voltage from the separate Fig. 4 WT group mean (−57.2 mV) using either (a) a constant current or (b) a passive conductance with hypothetical reversal −5 mV as in the [WT parameter example](https://github.com/JuusolaLab/SK_Slo_Paper/blob/a207530b6ad7377d63a779f2842ffce7f6f1c5c4/DynamicClamp_Isyn_NoCl.m#L33-L36). The measured responses under challenge have no role in selecting them. The dark-current prediction and conductance are the stationary membrane balance at that voltage. These are sensitivity tests. Fig. 4 may include some of the same cells.

Compare the group-anchored and isolated membrane on each column, using mean absolute error in mV for level and time course together, and mean absolute error after subtraction of each trace's mean to isolate modulation. Report mean bias, standard deviations, correlation at zero lag and errors relative to a constant resting voltage. A claim of general improvement on this file requires reducing both errors on every column. If either metric or the direction differs by column preserve the ambiguity. Compare current and conductance by the same rule. Report the authors' initial voltage (−65 mV) as a sensitivity at identical background choices, initializing gates at that voltage. No waveform from the inverse dynamic clamp can count as a prediction.

Only the authors' digital current/voltage time convention is being tested. The full optical repeat, adaptation prehistory, preparation-specific bandwidth, animal identities, physiological feedback and absolute calibration of the model LIC are unresolved. No accepted graph or flight path is changed.

## Observations

[Forward run, f98703d](https://github.com/TryDotAtwo/mukha/actions/runs/52123887839/job/161174806557) · [Code at measurement](https://github.com/TryDotAtwo/mukha/blob/f98703d94d25e1f081cef96435dee2c401c8bfe6/reference/wt_transfer.py)

The current matrix was 2,000 × 20. The WT response matrix was 1,000 × 6. The latter contains six selected column means, without independent animal identifiers. The table averages error over the six columns using equal weights. The last two columns restart the alternative backgrounds from the same −65 mV.

| VisTrans background | MAE, mV | Centered MAE, mV | Mean zero-lag r | Shared initial MAE | Shared initial centered MAE |
|---|---:|---:|---:|---:|---:|
| Isolated | 16.832 | 10.883 | 0.801 | 16.798 | 10.832 |
| Added current | 16.177 | 8.932 | 0.766 | 16.199 | 8.946 |
| Added conductance | 15.695 | 8.879 | 0.774 | 15.716 | 8.895 |

The tonic background improved both error measures in all six columns compared to either alternative at both starts. **All three lose to zero modulation** on centered error in every column. For a constant prediction, centered MAE equals the observation's mean absolute deviation, at most its population standard deviation. Those standard deviations are 4.018–6.553 mV. Even the smallest centered model error is 8.334 mV. The correlations alone were misleading. Centering is a waveform diagnostic, not a way of providing future offsets to the simulated controller.

A different set of potassium conductances is tested [separately](LI_CHANNEL_TRANSFER.md). No performance here establishes that a measured receptor generated the supplied LIC or that the cause of the residual is synaptic feedback.

[Данные и снимки](https://github.com/TryDotAtwo/mukha/releases/tag/molecular-ray-20261227) · [Графики](https://github.com/TryDotAtwo/mukha/releases/download/molecular-ray-20261227/visual.png)
