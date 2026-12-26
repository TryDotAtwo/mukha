# Can the current sensory inputs reach the teacher or the leg?

**Result.** No non-source spike is possible in the specified tonic point
model from rest. The seven heating cells alone have at most 2.938 mV
of summed drive above rest on any other cell for the original per-arista
allocation, or 6.741 mV even with the entire isolated rate on each cell.
The first threshold is 7 mV above rest. The same exclusion holds if both
DNp22 and the right extension afferent SNpp51 also emit arbitrary spike
trains separated by at least 22 ticks. In that joint case the strongest
outside cell moves to INXXX023 (904800), at most 6.969 mV.

This result is for the current point equations, all 167,216 body IDs and
25,587,572 directed pairs. It does not assert that the biological circuit
is silent. It assumes no other background, no previous state, no external
input on the other cells, no graded bypass or spontaneous release, one
fixed delay per point route and release no greater than one full point
contact. We allow every signed contact to be excitatory and every selected
contact to release at its upper limit. APL is treated as a point cell.
Measured chemical conductances, a graded APL model, other external inputs,
initial residuals, changes of delay within a route, nonstandard response
kernels or supra-unit release require their own bound. This is a mathematical
bound for the stated recurrence, not a floating-point equivalence result for
an arbitrary GPU binary.

## What the graph alone can exclude

[Threshold traversal](../../simplified_flight/threshold_graph.py) ·
[Application](../../simplified_flight/thermal_access.py) ·
[Run 51984178543](https://github.com/TryDotAtwo/mukha/actions/runs/51984178543)

Use the original [point impulse](../../simplified_flight/thermal_recruitment_boundary.py)
above rest. In mV per contact, for positive age j in 0.1 ms ticks,

    a = exp(-0.005), b = exp(-0.02)
    h(j) = (0.02 / 3) (a^j - b^j)
    K(r) = max over p = 1...r of
           (0.02 / 3) [ a^p / (1 - a^r) - b^p / (1 - b^r) ].

The units follow from the 20 ms membrane and 5 ms synaptic decays. For
minimum interspike interval r, K(r) bounds the complete train. The impulse
is positive and unimodal. A gap larger than r can be shortened by moving
the younger block one tick older up to the maximum, or the older block
one tick younger if the gap starts beyond the maximum. Each move preserves
the other gaps and does not decrease the sum. Pack every gap, add any
possible younger pulses and extend the older tail. For r = 22, the result
is 0.04554554656665 mV, giving floor(7/K)+1 = 154 contact units.
A nonrefractory binary source can be split by time modulo r, giving it
at most r units per contact in this first, coarse analysis.

Admit the declared seed vertices. A newly admitted vertex contributes its
**whole train bound** once to its outgoing neighbors, including parallel
edges. At fixed integer threshold k, close this rule until no vertex can
join. A first actual spike outside this set would need input from earlier
spikes inside the set and cannot reach threshold. Self-inputs cannot
initiate a first spike. Membership inside is necessary and may be very
loose. Feedback after possible first spikes is included.

To find all critical values at once, lower the threshold only to the
largest current incoming total among excluded vertices. No intermediate
larger value could admit a new one. By monotonicity the prior closure
persists. Induction over these levels proves that the entry value C is
the greatest integer threshold allowing each vertex, clipped above at
154. C = 0 means no path of positive capacity. This procedure works
for arbitrary nonnegative integral directed multigraphs. It uses incoming
rows when an outgoing index does not fit in the available working memory.
The application independently evaluates the first exclusion cut on the
original incoming CSR. No weight is inferred from a desired outcome.

* DNp22 (11872 and 12306) plus SNpp51 (913052) alone admit exactly these
  three vertices. The first candidate has 153 units. Both PPL101 cells
  and five of six right-leg motor readouts have C = 122. Any hypothesized
  additive contribution bounded above by d on **each** unseeded cell
  before its first spike would still exclude them if d ≤ 7 − 122 K(22)
  = 1.44344 mV (rounded). Flexor 1050031705 has C = 62 and needs more
  than 4.17617 mV. These are necessary bounds under the assumptions,
  never proposed stimulus settings or a prediction of sufficiency.
* Unrestricted warm sources admit 114,197 bodies. Adding the other three
  sources admits 114,198. The loose closure includes both PPL101 cells.
  Membership in this set cannot establish propagation. The operational
  adapter below resolves the ambiguity.

## Incorporating the actual source dynamics

[Adapter](../../simplified_flight/flight_reinforcement.py) ·
[Spacing solver](../../simplified_flight/tonic_cut.py) ·
[Run 51985210362](https://github.com/TryDotAtwo/mukha/actions/runs/51985210362)

The [tonic diagnostic](../../simplified_flight/thermosensory_probe.md)
interpolates three group means from Budelli et al. in a specific
preparation. A temperature history in the adapter's domain of 20–30 °C
cannot give a larger per-tick kick than its output at 30 °C. This statement
is about the adapter. The biological transient and trial variability have
no such demonstrated ceiling.

After a spike the cell resets voltage and trace, drops inputs until tick
R = 22 and may accept a new kick in that tick's finish phase. At prepare
R+j, a per-tick kick bounded by u contributes at most

    u a (1 - a^j) / (1 - a).

For feedback after reset replace K(r) with a finite-window upper envelope.
For a fixed oldest age k, the packed positive sum is
H(k) = h(k) + H(k−r), with H(k) = 0 for k ≤ 0. Take the running maximum
over 1 ≤ k ≤ j. This follows by the same packing argument and includes
inputs already in flight when the neuron reset. Add the bounds of every
incoming presynaptic train weighted by its contacts. The first j at which
the bound reaches 7 mV gives a conservative lower bound R+j on the
interspike interval. The isolated tonic crossing bounds the search horizon.

Start with isolated periods and the declared sources. Shorten the intervals
as required by feedback, and add any newly eligible cells. Recompute until
nothing changes. Intervals are positive integers decreasing on an expanding
finite set, so the update terminates. Soundness follows **at the resulting
fixed point** by contradiction at the earliest event violating the interval
or firing outside the set. All contributing earlier events obey the bounds.
A first outside event is excluded by K, and a too-early subsequent spike
by the reset envelope. Simultaneous events cannot contribute at the same
prepare tick. We test equality conservatively as eligibility.

| Allowed input | Source count | Largest outside bound in mV | Body |
| --- | ---: | ---: | --- |
| Per arista | 7 | 2.9375812 | 10736 |
| Per cell | 7 | 6.7403198 | 10736 |
| Per arista with DNp22 and SNpp51 | 10 | 6.9684687 | 904800 |
| Per cell with DNp22 and SNpp51 | 10 | 6.9684687 | 904800 |

The four upper bounds in this table are rounded upward. All four fixed
points exclude both PPL101s and all six monitored leg motor neurons.
An interval of zero in intervals.npz means excluded. The machine report
includes first and final interval vectors and controlling contributions.
A 10 s retention experiment with this stimulus route from rest cannot
demonstrate newly delivered reinforcement. The next discriminant is a
measured transient and a postsynaptic response or a background state
constrained independently of the desired pitch correction.
