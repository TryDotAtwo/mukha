# Current injection at the visual inputs to DNa02

## Question before reading the responses

The two untrained records have 18 and 10 spikes (−12°), then 15 and
10 spikes (+12°) in the two AOTU019 cells. Both AOTU025s are silent.
This is a population observation from 350 ms in a cockpit. The
[passive comparison](DNA02_INPUTS.md) rules out recruiting AOTU025
by changing only a passive shunt on the same drive.

A matched intervention on the neurons can discriminate a poor
intrinsic response model from a missing visual input. The
[Collie et al. dataset](https://zenodo.org/records/15474938)
provides two acute current injection archives with command, voltage
and rate. Use only these for the electrical check. No visual object,
P1 or walking condition is inferred from the response. Keep the
stimulus and recorded P1 columns separate. The paper describes
one-second steps. Use the recorded command for polarity, magnitude
and boundaries rather than constants in one stimulus generator.
The start and end time uncertainty of a transition is one stored
sample. Use the preceding 0.5 s for baseline and the corresponding
control at +3 s from the authors' [analysis](https://github.com/wilson-lab/CollieWilson/blob/65d72773121ffe148b56b8ba4f594a7a51c51789/Data_Analysis_Code/data%20processing/iinj_v_behavior.m).
Retain all movement states for an electrical test. Do not select
by turn, spike response or relative success in a simulated flight.

### Readout to establish first

Test whether we can recover the authors' detected event counts from
the stored causal rate. The [detector](https://github.com/wilson-lab/CollieWilson/blob/65d72773121ffe148b56b8ba4f594a7a51c51789/Data_Acquisition_Code/support%20scripts/convolveSpikeRate_input.m)
convolves a binary 20 kHz raster with a causal exponential, time
constant 2500 samples and final age 25000. The [export](https://github.com/wilson-lab/CollieWilson/blob/65d72773121ffe148b56b8ba4f594a7a51c51789/Data_Analysis_Code/pipelines/preprocess_iinj_acute.m)
selects every thirtieth sample starting with sample one. Verify
rather than assume this time base and kernel. If unsupported, retain
the recorded rate separately and leave the event test open.

With unit height K at age zero and r = exp(−1/2500), subtract the
previous stored rate times r³⁰ from the current one and divide by K.
Each of m new detections contributes in [r²⁹,1]. At most 30 old ones
drop out, each of size at most r²⁵⁰⁰¹. Thus the possible intervals

    [m r²⁹ − 30 r²⁵⁰⁰¹, m],  0 ≤ m ≤ 30

are disjoint, including for closely spaced detections. Propagate
rounding from the observed precision and convolution and check the
numerical residuals. Counts are detector outputs, without assuming
every peak is a biological spike. Contrast with the minimum point
spacing of 23 simulator ticks (46 acquisition samples), allowing
unknown times within a stored bin. If the rate supports finer timing,
check the implied raster by forward reconstruction before using it.

### Physiology

* For negative current, compare the passive rise at one model time
  constant (20 ms) against the late half of the 1 s command.
  Remove the matched control and preceding baseline. A unit-gain
  step predicts 1−exp(−1) relative to its plateau. Propagate the
  uncertainty of the command onset. Give the complete observed
  response and flag residual firing, unknown electrode dynamics and
  behavioral changes. The voltage per pA here is an effective somatic
  response under current injection, not a synaptic potential.
* Keep positive commands distinct. Compare paired rate change relative
  to the respective baseline and sham over the full command. A sterile
  rest-start LIF interpretation can be tested only with an independent
  voltage scale, threshold, and background assumption. Do not infer
  an input resistance from the desired positive rate. Different current
  amplitudes do not supply a common dose comparison.
* Pool trials within a dated animal first. Preserve separated conditions,
  report variation across animals, and retain missing/unmatched cases.
  Scope is a transfer check in males, not acquisition or control of the
  pitch apparatus. Use [Collie et al., Neuron](https://doi.org/10.1016/j.neuron.2026.01.001).
