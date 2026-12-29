# Faithful fly / Mun landing

Ardor continuation: [handoff](ARDOR_HANDOFF.md) and
[four-chat setup status](handoff/ARDOR_STATUS.md).
Large scientific inputs and outputs are distributed separately through
[GitHub Releases](https://github.com/TryDotAtwo/mukha/releases).
Original project code is MIT licensed; [third-party terms](THIRD_PARTY.md) remain
with their respective sources.

Research implementation in progress. The [current goal and acceptance criteria](WORK_PLAN.md#current-goal-for-the-simplified-simulator) cover visual pitch learning, ten-second recall and autonomous flight. A successful landing cannot substitute for passing
the biological and causal checks.

## Status of the embodied loop

The current [γ1 release law](remote_work/flight_vertical_20261226/LOCAL_EXPRESSION.md#can-m-still-change-release-after-ten-seconds)
cannot distinguish retention from erasure of the mark at ten seconds
under nearest-rounded binary64. Prior effects on the network remain
possible. [Probe scoring](simplified_flight/learning_evidence.md#interpreting-the-recorded-controls)
now distinguishes direction coverage from acquisition.

A [published DA and NO model](remote_work/flight_vertical_20261226/GAMMA_TIME_TRANSFER.md)
keeps an effect but permits at most a 6.92% loss of linear charge for
one second of effective overlap. Hige et al. observed a 90% loss after
a one-second odor pairing. The effective overlap and applicability
of the linear readout are unknown. No behavioral choice model drives flight.

The [γ1 paired-pulse check](remote_work/flight_vertical_20261226/GAMMA_DOUBLE_PULSE.md)
rules out rescuing the current 40 ms resource by merely extending
a passive mark, under a matched linear release observer. The minimum
discrepancies at minutes 3 and 4 remain 0.124 and 0.209 units of
normalized first amplitude after allowing for plot resolution and
unknown covariance. [Before training](remote_work/flight_vertical_20261226/GAMMA_DOUBLE_PULSE.md#the-basal-pulse-pair-already-distinguishes-the-model),
even complete depletion in that model gives a ratio of at least 0.99995.
The largest upper reading of the baseline paired-pulse ratios is 0.7611.
No currently verified retention rule is active.

[Left foreleg measurements](remote_work/flight_vertical_20261226/BRK_POSTURE.md)
show opposite posture dependence in the extensor and one accessory
flexor. The current drive lacks a left knee input and the two
accessory actuators. Both primary flexor channels lack an assignment
in the [nerve-filtered map](simplified_flight/motor_transfer.md).
[GFC4 and the ten primary candidates](remote_work/flight_vertical_20261226/FAST_FLEXOR.md)
do not identify a unique fast flexor.
In an isolated [test of right knee feedback](remote_work/flight_vertical_20261226/PASSIVE_RECRUITMENT.md)
an imposed synchronous train produced 2.568 mV in primary flexor
candidate 810098. Cutting IN21A022 output left 1.135 mV. The direct
sensor alone could not recruit any of its 23 linked relays from rest.
The physiological input timing is unknown.
The [bilateral angle readout](remote_work/flight_vertical_20261226/BRK_POSTURE.md#can-the-physical-cockpit-supply-the-same-postures)
preserves the physical trajectory but neither of its two angle conventions
reaches the experimental flexed range within the nominal joint limits.

The [right T1 claw order test](remote_work/flight_vertical_20261226/CLAW_HISTORY.md)
finds that two cascaded positive low-pass stages after a monotone
angle transducer cannot describe 36 of 40 exported cluster and order
traces exactly. It leaves room for tracking and optical error and
for other dynamics. An [adaptive candidate tested on faster movement](remote_work/flight_vertical_20261226/CLAW_TRANSFER.md)
has aggregate MSE 0.1523 against 0.0731 for the constant baseline.
None of the traces calibrates a spike gain.

[Visual access to the learning contacts](remote_work/flight_vertical_20261226/VISUAL_CONTACT_ACCESS.md) · [Two recorded histories and controls](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/2dc1a8c7f4fdc31fea01475308b97838d28dff93/flight/visual-access-20261229)

Five of 206 KCγ-d fired in both untrained pitch records. The first
difference in their spikes came **after** the earliest MBON11 difference.
Direct visual projection input alone recruited none on those histories.
None of the R7/R8 inputs to aMe12 received light in this configuration.
A separate [optical replay](remote_work/flight_vertical_20261226/INNER_RETINA.md) registered 2,606 R7/R8 axes and found
contrasts through the window. The candidate chemical transfer remains
unresolved under joint measurement uncertainty.

Even arbitrary depression on all 233 selected KCγ-d and KCαβ-p
pairs from entry [cannot alter the first motor difference](remote_work/flight_vertical_20261226/VISUAL_MOTOR_PREFIX.md)
at 130.8 ms. This covers the two recorded starting states with
all other contacts fixed. Later motor effects and other routes
remain open.

[Finite exposure and passive continuation](remote_work/flight_vertical_20261226/FINITE_EXPOSURE.md) · [States and measured events](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/eba7c67d9b566f29fbd7ca395bce3fd352053105/flight/finite-input-20261229)

The molecular pitch command can close an external heating and induction
window while continuing the same physical state. A 5 ms pulse advanced
one sensory spike by 0.1 ms. The change could arrive only after the
window. All 1,692 selected pairs had the same input as in the sham.
A fresh inference process reproduced the following 5 ms byte for byte.
[The independent recording comparison](remote_work/flight_vertical_20261226/GAMMA_COHORT.md#the-response-rule-does-not-transfer-unchanged)
shows that the unheated model PPL burst exceeded the largest equal-length
window even in the shock records.

The [ordinary session](simplified_flight/pitch_session.py) can restore
the full network and molecular eyes, turn off induction and separately
[keep or erase the previous γ1 mark](remote_work/flight_vertical_20261226/MARK_CONTROL.md).
In a 20 ms passive continuation, erasure shifted an MBON spike by
0.1 ms and subsequently affected 137 cells. All 135 recorded foreleg
motor candidates had identical voltage histories. The motor drive was
held at its zero lower bound. This was a sham exposure, **not acquired
pitch control**. [Archived result](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/625f50380708c431341755a2e721c9b8febec93c/flight/mark-probe-20261229).

In a [replay of direct steering inputs](remote_work/flight_vertical_20261226/DNA02_INPUTS.md)
both DNa02 cells stayed silent and reached reconstructed minima between
−134 and −161 mV. Their same cholinergic input alone supported 27–29
spikes in 350 ms. The signed current model needs an independent check
of voltage dependence. No inhibitory input has been removed in flight.
Keeping the original current at rest excludes the first spike for all
four DNa02 records over the stated reversal range. Transferring a
published VNC conductance table leaves all ten primary flexor
candidates below threshold even with only excitatory input.
This is conditional on the archived input trains. The
[acute AOTU assay](remote_work/flight_vertical_20261226/AOTU_CURRENT.md) finds a faster initial response
to negative current in both cell types than the pure 20 ms passive
prediction, with remaining access and spike-detection uncertainty.
For both archived poses even removing all direct inhibitory point
arrivals to [LC10a](remote_work/flight_vertical_20261226/LC10_ENTRY.md)
leaves every cell below threshold. The highest depolarization is
1.613 mV against 7 mV required in this profile.

The [internal temperature pathway](remote_work/flight_vertical_20261226/INTERNAL_HEAT.md)
has four AC candidates and 253 anatomical contacts onto LPN.
The point profile transmits zero current there. The observed extra
rise of the intact group compared with AC silencing was about 3.29 Hz
for stable 25 to 30 °C heating. Five receptor transcripts are represented
in the independent LPN cluster. The temperature of the brain during
the brief arista probe and AC contribution to PPL101 are unknown.

Two limitations preclude interpreting this signal as reinforcement or
ten-second retention. The modeled [ambient teaching bursts](remote_work/flight_vertical_20261226/TEACHER_BACKGROUND.md)
exceed the concentration of peaks in the comparison cohort. Their
recruitment depends on [unmeasured antennal spike timing](remote_work/flight_vertical_20261226/ANTENNA_AMBIENT.md).
The [current contact law](remote_work/flight_vertical_20261226/LOCAL_EXPRESSION.md) loses its
direct release contrast before the delayed test. Independent
[KC to MBON recordings](remote_work/flight_vertical_20261226/MBON11_OBSERVATIONS.md) and
[spike to muscle calibration](remote_work/flight_vertical_20261226/FLEXOR_PROBE.md)
remain necessary. The [spatial APL and retinal current test](remote_work/flight_vertical_20261226/RETINAL_SLOPE.md)
covers a different profile from this passive read.

[Reconstruction of the γ1 recording](remote_work/flight_vertical_20261226/GAMMA_COHORT.md) · [Numerical results and physical trajectories](https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/tree/3b0324863ebc17a10f06219426d0b3e1a08bc801/flight/assembly-and-observer-20261229)

The 192 published odour responses agree with the five-second stimulus
rate minus the preceding three-second rate. At five minutes all 12
MBON11 animals had a negative differential change, averaging −32.85 Hz.
This defines a measurement for a future matched experiment. No dopamine
calibration or flight skill follows from the data alone.

[Passive throttle balance](remote_work/flight_vertical_20261226/THROTTLE_BALANCE.md)
identified full throttle at +12° on the original slider **with no leg
contact**. A separate opposed-rack option keeps the unloaded command at
zero on both tilted mounts. At +12° a passive leg still contributes
0.986%. The fixed extensor pulse moved this mechanism through contact and
changed actual thrust in an upright wiring test. No acquisition or launch
is inferred from it.

[Thermal route to the front leg](remote_work/flight_vertical_20261226/VP2_MOTOR_ROUTE.md)
corrects a gain mismatch. The 82-contact relay transmits in the signed
point recordings. DNa02 remains silent on both. Even with every sign
made positive, the isolated chain fails at IN03B019 because of the
presynaptic recovery interval. Other routes are still possible.

## Physiological inference

[Passive knee measurements and assembly](remote_work/flight_vertical_20261226/PASSIVE_KNEE.md)

Switching the right knee to a population-reference spring at insertion
caused lateral slip before the first neural tick. Applying it throughout
preparation and use restored contact but gave only positive changes in
applied command on the two recorded extensor schedules. The positive
start worsened. Both variants are optional mechanical sensitivity tests.

[Motor projection and the exit nerve check](remote_work/flight_vertical_20261226/FORELEG_CENSUS.md) · [Motor events and controls](https://github.com/TryDotAtwo/mukha/releases/tag/pitch-foreleg-20261229)

A mirrored right leg can move the stick in both directions. A replay improved
both poses only with two disputed motor assignments. Excluding them produced
one-sided control for both archived schedules. Twitch amplitudes and effector
sides remain unresolved. This is a mechanical diagnostic with learning off.

[Continuous vision on the physical pitch bench](remote_work/flight_vertical_20261226/AMBIENT_LIVE_RESULT.md) · [Data](https://github.com/TryDotAtwo/mukha/releases/tag/visual-sustained-20261229)

Both poses recruited the same extensor at different times. The error grew
at negative pitch and decreased slightly at positive pitch compared with
motor-off. Learning was disabled. [Crossing the recorded spike times](remote_work/flight_vertical_20261226/PITCH_CROSSED.md) left the pitch command one-sided at both poses.

[Delayed motor events and two T5 tests](remote_work/flight_vertical_20261226/RECTIFICATION_RESULT.md) · [Data](https://github.com/TryDotAtwo/mukha/releases/tag/visual-response-20261228)

A recorded 40 ms retinal pulse changed right extensor timing on a common diagnostic background. Only one pose changed the applied stick command and its error worsened. The calculation ends with a retinal clamp. Learning and sustained control remain open.

[T5 anatomy and somatic recordings](remote_work/flight_vertical_20261226/CABLE_RESULT.md) · [Conductance bounds](https://github.com/TryDotAtwo/mukha/releases/download/visual-cable-20261227/visual.png) · [Phase test](https://github.com/TryDotAtwo/mukha/releases/download/visual-cable-20261227/response.png)

Fine label geometry rules out a uniform scaling of the coarse T5 shaft estimates in the targeted sample. Complementary phases expose a directional voltage signal in recordings. The whole-cell origin of this contrast remains open.

[Paired photon and direction results](remote_work/flight_vertical_20261226/COLUMNS_RESULT.md) · [Public archive](https://github.com/TryDotAtwo/mukha/releases/tag/visual-columns-20261227) · [Measurements](https://github.com/TryDotAtwo/mukha/releases/download/visual-columns-20261227/visual.png)

The continuous column camera now drives molecular absorption on the physical pitch rig. Both T4 and T5 contribute to the VS difference. The current bilateral model fails the expected direction in right T5c and T5d for the 25°/1 Hz test. No motor spike was observed in these 40 ms windows.

[First molecular cockpit frames](remote_work/flight_vertical_20261226/PITCH_MOLECULAR.md) · [Field stimulus](remote_work/flight_vertical_20261226/FIELD_MOLECULAR.md) · [Initiation bound](remote_work/flight_vertical_20261226/RELAY_ENVELOPE.md) · [Seven generated datasets](https://github.com/TryDotAtwo/mukha/releases/tag/visual-gain-20261227) · [Cockpit readout](https://github.com/TryDotAtwo/mukha/releases/download/visual-gain-20261227/response.png)

The eye-to-pilot connection ran at both tilts. No motor spike was observed over the first 40 ms. The small movement at negative tilt was passive.

[Full graph in darkness](remote_work/flight_vertical_20261226/INTRINSIC_FULL.md) · [Independent electrical transfer](docs/TEMPORAL_TRANSFER.md) · [Archive](https://github.com/TryDotAtwo/mukha/releases/tag/dark-relay-20261227) · [Plot](https://github.com/TryDotAtwo/mukha/releases/download/dark-relay-20261227/visual.png)

A molecular disturbance recruits a growing response in one recurrent visual group even after holding the subsequent receptor outputs at their resting level. The trial has five active molecular receptors. Separate simulations match the three published artificial displays of the Borst model but miss the absolute response to current. No network parameters have been tuned to hide the growth.

[Spontaneous Gq](docs/DARK_GQ.md) · [Five free membranes and L2](remote_work/flight_vertical_20261226/INTRINSIC_RETINA.md) · [Calcium bound](docs/CA_FIRST_OPEN.md) · [Архив](https://github.com/TryDotAtwo/mukha/releases/tag/retinal-dark-20261227) · [График](https://github.com/TryDotAtwo/mukha/releases/download/retinal-dark-20261227/visual.png)

An opt-in Gq clock produces dark current and a downstream L2 response without injecting voltage. In the tested projection a matched pulse and a dark branch resumed from the same active state. The conditional first-opening calculation restricts the calcium mechanism. The whole-cell detector and [exact recorded optical waveform](docs/R16_INPUT.md) remain open.


[Return census](remote_work/flight_vertical_20261226/RETINAL_RETURNS.md) · [Active L2 loop](remote_work/flight_vertical_20261226/L2_RECEPTOR.md) · [Intervention](remote_work/flight_vertical_20261226/L2_LOSS.md) · [Данные и расчёты](https://github.com/TryDotAtwo/mukha/releases/tag/retinal-return-20261227) · [График](https://github.com/TryDotAtwo/mukha/releases/download/retinal-return-20261227/visual.png)

The original relay has no graded return to the registered outer receptors. A receptor-specific L2 pathway now closes a measured anatomical loop with an explicitly provisional conductance. It reproduces pending-state continuation, yet adding it worsened the response error on each WT column at the prescribed current. Removing the terminal conductance and holding its background give opposite conclusions about modulation. Neither test establishes a biologically faithful optical system.

[Optical chemistry](docs/ABSORBED_LIGHT.md) · [One registered ray in MaleCNS](remote_work/flight_vertical_20261226/MOLECULAR_RAY.md) · [WT and mutant transfer](docs/LI_CHANNEL_TRANSFER.md) · [Machine-readable results](https://github.com/TryDotAtwo/mukha/releases/tag/molecular-ray-20261227) · [Plot](https://github.com/TryDotAtwo/mukha/releases/download/molecular-ray-20261227/visual.png)

The opt-in CPU receptor now separates input arrivals from molecular reaction hazards. A diagnostic ray reached the L1, L2, Mi1 and Tm3 cells through the published anatomy. One Tm3 voltage appeared one tick late due to rounding. The [bright-flash amplitude](docs/BRIGHT_RESPONSE.md) is strongly dependent on the dark voltage. A tonic input brought the peak into the typical range but failed the [naturalistic time-course comparison](docs/WT_TRANSFER.md). The native CUDA path remains separate.

[Current-step observation](remote_work/flight_vertical_20261226/IMPEDANCE.md) · [Molecular response](docs/QUANTUM_CLAMP.md) · [Data](https://github.com/TryDotAtwo/mukha/releases/tag/relay-physiology-20261227) · [Plot](https://github.com/TryDotAtwo/mukha/releases/download/relay-physiology-20261227/visual.png)

The historical photoreceptor code changes the effective photon hazard with molecular state. A single G protein can produce a current, but the original model lacks the spontaneous source after a dark reset. The published relay, input calibration and biological flight claims remain separate.

[Matched light-offset control](remote_work/flight_vertical_20261226/L1_ON.md) · [One-receptor voltage bound](remote_work/flight_vertical_20261226/RETINAL_RANGE.md) · [Curves](https://github.com/TryDotAtwo/mukha/releases/download/vision-voltage-20261226/visual.png)

The optional relay profile gives Mi1 and Tm3 continuous output on all of their annotated outgoing pairs. Both cell populations cross below their initial voltage even when illumination continues. The direct pixel increment also cannot span the observed photoreceptor voltages in isolation. Both physiological tests remain open. A [dark perturbation](remote_work/flight_vertical_20261226/EQUILIBRIUM.md) grew 14.47-fold and 13.82-fold within one period on the two recurrent components without a single spike. The current relay is unsuitable for interpreting natural vision.

The full signed graph now supports [contact-resolved APL feedback](remote_work/flight_vertical_20261226/LOCAL_APL.md) with an active restart and independent numerical check. The chosen fast direct path cannot explain the late KC response. Absolute synaptic gains and the slow mechanism remain open. [Refractory correction](remote_work/flight_vertical_20261226/REFRACTORY.md) · [Generated data](https://github.com/TryDotAtwo/mukha/releases/tag/physiology-apl-20261226)

## Flight status

[Model and decision audit](docs/FLIGHT_DECISION_AUDIT_20261226.md) · [Free rocket logs](https://github.com/TryDotAtwo/mukha/releases/tag/rocket-launch-20261226) · [Controls and synaptic histories](https://github.com/TryDotAtwo/mukha/releases/tag/pad-controls-20261226)

The signed CPU profile produces physical lever motion. The free rocket left the ground before permission, including with visual contrast removed. With a damped throttle and a delayed display, motor responses changed at the cue but the foot lost contact. [Retaining the grip](remote_work/flight_vertical_20261226/PAD.md) was tested on recorded muscle input. The current live profile runs with induction disabled. [Synaptic screening](remote_work/flight_vertical_20261226/TERMINALS.md) did not demonstrate learning or retention. The earlier CUDA experiments use a different profile.

## Visual transmission on the full MaleCNS graph

[350 ms pitch experiment](remote_work/flight_vertical_20261226/RESPONSE.md) · [LLPC3 intervention](remote_work/flight_vertical_20261226/CLAMP.md) · [Motor input bound](remote_work/flight_vertical_20261226/READOUT.md) · [Recorded eyes and controls](https://github.com/TryDotAtwo/mukha/releases/download/pitch-motor-20261226/response.png). Vision changes the applied pitch command in three of the original eight scenarios. All four flexor channels remain silent. No acquisition or autonomous flight has been demonstrated.

[Short physical loop](remote_work/flight_vertical_20261226/LIVE.md) · [Observations](https://github.com/TryDotAtwo/mukha/releases/tag/live-pitch-20261226) · [Research status](remote_work/flight_vertical_20261226/RESULT.md). One first visual spike difference in eight 175 ms episodes under a conditional signed profile. The six knee motor channels had unchanged spike trains. Learning and flight remain open.

The [2026-12-26 report](remote_work/flight_dual_20261226/RESULT.md) traces two prescribed binocular movements through the [resident simulator](simplified_flight/). The point-event control passed. Neither motion drove a point spike in the 880 ms comparison window. Acquisition, recall and independent flight remain open. [Generated observations and controls on Hugging Face](https://huggingface.co/datasets/TryDotAtwo/mukha-flight-dual-20261226/tree/2f75000bb2293d3896626f5918affa4c0583d50d)

[Conditional transmission](remote_work/flight_dual_20261226/TRANSMISSION.md) tested the recorded VS signal without giving the receiver a stationary comparison scene. In an isolated descending cell, interspike intervals distinguish the two pitch directions at every tested phase. Negative pitch still reproduces the stationary train. The [event arrays and timing controls](https://github.com/TryDotAtwo/mukha/releases/tag/visual-transmission-20261226) cover prescribed input with induction disabled.

The [matched vertical motion tests](remote_work/flight_vertical_20261226/RESULT.md) compare the right T4 and T5 pathways at a fixed gaze. Both tilts produce distinct interval sequences in the conditional receiver, but no T4/T5 exceeded the criterion in the original calculation without CT1. The [Tm flash comparison](remote_work/flight_vertical_20261226/TM_SIGN.md) identifies a missing negative response. [Generated arrays](https://github.com/TryDotAtwo/mukha/releases/tag/vertical-vision-20261226).

The [CT1 intervention](remote_work/flight_vertical_20261226/CT1.md) and [bilateral eye coordinates](remote_work/flight_vertical_20261226/RAYS.md) produce above-threshold selectivity in a subset of T5. VS still responds with the wrong sign to upward motion. [Input bounds](remote_work/flight_vertical_20261226/TM_ENVELOPE.md) exclude a fix through upstream drive alone for the selected L2/L3 to Tm pathways. These are regional hypotheses. [CT1 and VS release](https://github.com/TryDotAtwo/mukha/releases/tag/ct1-vertical-20261226).

## Implemented

- Provenance-locked MaleCNS import, complete candidate-population incoming CSR,
  source-row identities, annotations and boundary accounting.
- Pinned original Shiu model and a deterministic Brian2 numerical fixture.
- PyTorch oracle and native C++ FP32 stepping behind a Rust-owned C ABI wrapper.
- Native checkpoint save/restore and artifact hash verification.
- Stateful CUDA photoreceptors with external photon input and a Rust C ABI
  wrapper (`photon` feature); see [PHOTON_NATIVE_API.md](docs/PHOTON_NATIVE_API.md).
- Native image-to-photoreceptor integration with explicit engineering optical
  assumptions, recorded image hashes and exact fresh-process continuation;
  see [VISUAL_INPUT_PIPELINE.md](docs/VISUAL_INPUT_PIPELINE.md). Real MaleCNS
  optical registration and spectral calibration remain unresolved.

The native CPU backend and experimental persistent CUDA/cuSPARSE backend passed
the same numerical fixture; CUDA checks ran on a physical RTX 3070 Laptop;
see [CUDA_PROBE.md](docs/CUDA_PROBE.md). Neither backend has yet reproduced the
full MaleCNS biological experiments. A physical body/contact diagnostic and its
recording exist ([BODY_DIAGNOSTIC.md](docs/BODY_DIAGNOSTIC.md)); they are not driven
by the CNS. There is no trained rocket pilot or completed KSP bridge.

Rust now drives persistent CUDA state directly with the optional `cuda` feature.
A full original Shiu sugar pilot has run, but its comparison with Brian2 failed:
the first near-threshold spike shifts by one tick at 436.4 ms. This discrepancy
is explained by a controlled precision comparison. Native FP64 now matches all
9,440 Brian2 spike events for this pilot; biological replication is not passed.
Use feature `cuda64` after building `tools/build_cuda64.cmd` for this reference path.

The Molab full-CNS visual flash diagnostic and its corrected photoreceptor
variant are recorded in [VISUAL_CAUSALITY.md](docs/VISUAL_CAUSALITY.md).
The controlled old/new bridge comparison preserves the L1/L2 response, but
the visual biological gate remains failed. The measured GPU bottleneck and
negative launch-tuning results are in
[PHOTON_PERFORMANCE_2026-09-24.md](docs/PHOTON_PERFORMANCE_2026-09-24.md).

## Reproduce current checks

Use Python with `requirements-reference.txt`, Rust and a C++17 compiler.
The reference scripts also support Brian2 installed under `build/python-reference`.
Run from this directory:

```powershell
python tools/fetch_reference.py
python tools/check_brian_reference.py
cargo build --release --offline
.\target\release\faithful-fly.exe fixture build/brian_fixture.json build/native_trace.json
python tools/check_native_reference.py
python -m pytest tests/test_connectome.py -q
.\target\release\faithful-fly.exe verify-graph data/derived/malecns_v1_candidates
python tools/verify_malecns_csr_semantics.py
python tools/verify_graph_semantics.py
```

The fast CSR check verifies file hashes, array shapes, all index bounds,
strict ordering within every postsynaptic row, unique source-row and body IDs,
and the manifest's contact, self-edge and isolated-node totals. The subsequent
source-semantic check rereads every retained row from the original Feather
export and compares its endpoints and contact count. Neither establishes
transmitter signs, neural dynamics or biological completeness.

Offline Cargo requires cached dependencies; otherwise use the ordinary online
build. Source acquisition and graph construction are separate bounded operations:
`tools/fetch_malecns.py`, `tools/audit_malecns.py`, `tools/build_connectome.py`.
The builder refuses an existing output directory. Do not overwrite source data.

Reports in `reports/` distinguish numerical fixtures, source provenance and
graph integrity. Raw datasets and large generated traces are ignored by Git.
See `docs/NUMERICAL_CONTRACT.md` for the integration schedule and units.
