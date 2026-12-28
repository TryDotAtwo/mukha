# T5 motion compared with isolated frames

Before reading the static responses use the [original recordings](https://github.com/reiserlab/T5ConductanceModel/tree/fe52053dda84d49a124e6c1f141dd461eba9630c)
and [Fig. 3B position convention](https://elifesciences.org/articles/50706#fig3).
The paired phase result alone does not separate PD enhancement from ND suppression.
Match exactly on recording, duration, stimulated coordinates, starting frame and
physical direction. Phase numbers alone can reverse the intended motion.

For each separate trial subtract its own mean over the common support before
zero. Integrate the stored piecewise-linear voltage on the recorded clock.
Frame one is a control before motion. The second frame is the first time
the directions differ. Subtract the response to the first flash and the
response to the second flash shifted by one step. Use the physical step
without a latency shift to avoid contaminating it with the following stimulus.
Average complementary starts within a recording before grouping by spatial
width and step duration. A positive PD residual or negative ND residual
can explain a positive motion gap. Report the first-frame discrepancy and
the number of records exceeding its magnitude without selecting cells.
Also show every supported prefix within one cycle. Never extend missing tails.
The comparison includes adaptation and other history effects. It cannot
identify a synapse or equate somatic voltage with terminal calcium.
