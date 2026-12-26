# Can a different warm-afferent waveform or omitted motor unit change access?

The [first cut](THERMAL_ACCESS.md) allowed over 114,000 cells when VP2
timing was unconstrained except for the refractory period. Every recruited
cell immediately acquired the same worst-case firing rate. That makes a
thermal transient and sustained onward communication hard to distinguish.
First tighten the bound using the known reset dynamics. No thermal waveform,
DC offset or unobserved connection is chosen from an outcome.

The [motor annotation table](../../reports/malecns_motor_candidates.csv)
also provides a reason to expand the diagnostic outputs beyond the six
in the current [pilot](../../simplified_flight/resident_pilot.py).
Select every right-soma, T1, ProLN main flexor, extensor and accessory
tibial flexor by source type. This selects possible readouts. Soma side
and a predicted cross-dataset join cannot establish target force or a
single-cell experimental match.

## Test before seeing results

1. Allow all seven VP2 cells any sequence with spacing at least 22 ticks.
2. Include arbitrary firing at the same limit by both DNp22 and right
   SNpp51, even without their normal inputs. Include the maximum positive
   R8y increment for each body separately from the [18 scenes](JOINT_CUT.md).
3. Also allow every identified accessory flexor in that roster to fire at
   arbitrary times with the same spacing. This gives any central contacts
   of those motors a chance to affect the result. Count imposed events
   separately. Mechanical feedback through the named sensory inputs is
   already relaxed to arbitrary timing.
4. Further allow all right ProLN SNpp39, SNpp41, SNpp51 and SNpp53 bodies
   as in the [earlier foreleg study](../../simplified_flight/foreleg_first_hop_check.py).
   This is a joint upper limit. These cells need not encode the same motion.

Use the entire published point graph, quiet start, empty queues and
initially zero local memory. Positive full-contact envelope for each
synapse, constant delay per edge, no other background, no graded path.
Report the six pilot motors, omitted motor candidates, PPL101, and the
first exclusion boundary. A nonempty admitted set is only a candidate
for a physical time-domain trial. An excluded target cannot spike
under these hypotheses for any duration.

## Calculation

For a source with minimum separation r, pack the positive unimodal impulse
at lags 1 through n. For each residue modulo r, accumulate contributions
at spacing r, then take the running maximum over the oldest lag. This
bounds every train in the first n ticks of integration, by the gap
contraction argument in [the original derivation](THERMAL_ACCESS.md).
For each incoming pair, multiply by its own contact count and sum. Add
the geometric upper bound for external finish increments of that cell.
A threshold crossing at age n after readiness requires this sum to exceed
7 mV. Both voltage and synaptic trace reset at a spike. The earliest
admissible n gives a minimum interval of 22+n for a regular point cell.
A binary nonrefractory exception may fire every tick after admission.

Start with the forced set alone. Recompute first-spike eligibility from
the entire-train bound and relax the interval at every possible output
until no interval changes. A neuron currently excluded contributes zero.
Adding sources and reducing a spacing can only increase the available
suprema. Time induction on actual events proves the resulting certificate.
All earlier spikes in the closed set satisfy the intervals, so the
next cannot violate an interval or be a first spike outside the set.
Self and recurrent contacts use the same rule.

The [implementation](../../simplified_flight/point_spacing.py) rounds
positive terms up to an integer grid determined by the largest incoming
row, signal magnitude and signed accumulator width. It retains impulses
until the sum of even an unrestricted binary tail is below one grid unit
and adds one unit for the infinite envelope. Finite-age searches stop at
that horizon with a conservative lower bound if necessary. These are
bounds on the mathematical point equations, not equivalence of floating
implementations.

## Observed extent of the exclusion

[Compiled analysis](https://github.com/TryDotAtwo/mukha/actions/runs/51992976707) ·
[Motor roster and cases](../../simplified_flight/refire_access.py)

| Arbitrary sources plus any indicated optical input | Forced | All eligible | Unforced eligible right motor candidates |
|---|---:|---:|---|
| VP2 | 7 | 22,562 | 804257, 810098, 815678, 1050091581 |
| Add view and knee | 10 | 22,578 | 804257, 810098, 815678, 1050091581 |
| Add every accessory flexor | 19 | 22,586 | 804257, 810098, 815678 |
| Also allow all four sensory types | 28 | 22,600 | 804257, 810098, 815678 |

The initial [scalar attempt](https://github.com/TryDotAtwo/mukha/actions/runs/51991429249)
timed out in the second case after logging the first result. Batching
the integer sums preserved the first case's 88 rounds, count, motor set,
two PPL cells and limiting row 808635 at 6.99985833 mV. The completed
run saves every final interval and voltage ceiling. All four closures
admit both PPL101 cells. The first shrinks the earlier upper set of
114,197. None of the four establishes a positive relay. A supremum
assigned to every input of every cell independently cannot show that
a physical history realizes those maxima together. Under the actual
tonic input the [much stronger exclusion](JOINT_CUT.md) applies.

### Biological meaning of the extra outputs

The pilot reads both extensors, four of five main flexors and none of
nine accessory flexors under the declared annotation rule. The extra
main flexor 1050189039 stays below 1.692 mV above rest even in the
largest case. The accessory candidate 1050091581 is admitted without
exogenous motor activity. Its recruitment and muscle effect are unknown.

[Azevedo et al., Fig. 3–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC7347388/)
measured a slow unit firing near 30 Hz at rest, with fast and intermediate
units silent. Decreasing slow-unit firing reduced baseline force. Later
[anatomy, Fig. A13](https://faculty.washington.edu/tuthill/docs/azevedo24_appendix.pdf#page=34)
places the R35C09 example in the accessory group. Its specific male
body ID and untrained force response in the cockpit are unknown.
Assigning 30 Hz to all flexors or treating repeated muscle spikes as
one interchangeable activation would import an unsupported motor model.
[Soma side and the 815678 predicted crosswalk](../../docs/MOTOR_MAPPING_EVIDENCE.md)
also carry distinct uncertainties. The source extensor label is supported
by curated group 11706 despite a disagreement for predicted ID 22126.
No readout or muscle coefficient has been changed.
