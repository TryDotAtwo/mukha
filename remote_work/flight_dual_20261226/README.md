# MaleCNS visual transmission experiments

[Full graph](RESULT.md) · [Single-scene and relay results](TRANSMISSION.md) · [Generated event arrays](https://github.com/TryDotAtwo/mukha/releases/tag/visual-transmission-20261226) · [Generated dataset](https://huggingface.co/datasets/TryDotAtwo/mukha-flight-dual-20261226/tree/2f75000bb2293d3896626f5918affa4c0583d50d) · [Manifest](https://huggingface.co/datasets/TryDotAtwo/mukha-flight-dual-20261226/blob/2f75000bb2293d3896626f5918affa4c0583d50d/manifest.json)

## Scope and layout

The public archive contains generated observations from a prescribed stimulus, with no training claim. The GPU worker read this exact revision anonymously. Its SHA-256 is `d014a1d56b7c210babad797a8bcf81a3b0d37b2ffc5e077ab9bb81c55f69194f` (40140800 bytes). The three supplementary result files are separately accessible at that revision.

The scripts are records of the executed experiments. They assume the pre-existing input bundle, third-party resources, graph and compiled libraries documented in [SHA256SUMS](SHA256SUMS). These inputs are not part of this output dataset. The workers used CUDA 12.4, PyTorch 2.6.0+cu124, Python 3.11.11, NumPy 2.1.3, SciPy 1.17.1, PyArrow 26.0.1 and MuJoCo 3.14.0. The resident pilot and measurement code are under [simplified_flight](../../simplified_flight). The base CUDA and point operators are under [hige_order_20261106](../hige_order_20261106).

The first multi-cell observation used [the frozen hook](binocular_full_boundary.py) in the worker's incoming directory. The later [single-event control](point_control.py) uses the extended version in simplified_flight, passed through the worker's check directory. The graph envelope stage uses the repository import in [propagation_limit.py](propagation_limit.py) and the same point profile as the original flat worker layout. These individual harnesses do not provide a standalone flight application.

## From graded vision to descending output

## Before running

Use one verified two-card RTX 3060 worker. Each device runs its own full
MaleCNS trajectory with induction off. Keep the 0.1 ms clock, native
delays, point and APL operators and ordered FP64 accumulation. The two
interventions have different stimuli. They do not constitute a scaling test.

1. Hold the archived right gaze and the zero and mirrored pitch inputs
   fixed. In the original full-graph run (63779334) VS 10112 had opposite
   moving-window signs while the recorded descending cells stayed identical.
   Extend the candidate graded output of the focal T4d to its anatomically
   selected right T4d cohort. Preserve contact counts, remove corresponding
   point contributions exactly once and keep the original focal route.
   Compare the live additional release with the same additional routes held
   at their resting release. Subtract each arm's own stationary control.
   Report signed changes in VS during ticks [1200,4200), [4200,7000) and
   [8000,10000), the first changed descending and motor activity, and the
   muscle effect. An altered VS without downstream transmission leaves the
   descending route open. Do not select a gain using these trajectories.
2. Rotate the upright scene in opposite yaw directions at fixed eye poses.
   Check the projection sign with a world landmark and compare with a
   stationary case and an occluded window before neural interpretation.
   Follow the measured retinal changes on the existing circuit to the
   observed descending and neck-related cells. Report the limits of the
   installed visual pathways. A null cannot reject a missing graded pathway.

For each branch check continuation using the active snapshot and the same
subsequent observations. A distinction in a prescribed scene is a diagnostic.
The causal neck/limb controller, unreinforced recall after ten seconds and
whole flight still require actual feedback through the body and passive controls.

## Full population observation after the two descending nulls

The two direction contrasts reached VS without changing the sampled descending
or motor outputs. Test whether the null is confined to those samples. For
each active configuration compare positive and negative across all 167216
point slots for every tick after the common fork. Two independent owners
read that same fork. Require byte equality against each parent's recorded
voltage, synapse and spike arrays before interpreting the added observations.
Keep the same voltage floor and report exact spike differences by tick and
cell, even if total counts cancel. Separate APL cable states and unobserved
biophysical mechanisms are outside this test.
