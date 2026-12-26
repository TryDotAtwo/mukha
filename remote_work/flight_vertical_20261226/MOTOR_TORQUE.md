# Retained torque under wing steering motor interventions

[Regensburg primary dataset](https://doi.org/10.5283/epub.59672) ·
[Author analysis](https://epub.uni-regensburg.de/59672/1/apkc_CRISPR_torquelearning_MNs.html)
· [Input manifest](https://epub.uni-regensburg.de/59672/1/b1b3_apkc.yml)

Use the same [time metric and scoring code](TORQUE.md) as for the
separate side-balance recordings. For each genotype use every trace
included by the authors in YAML. Do not reselect from comments,
apparent response, flight quality or effect direction. Reject a
different phase sequence or nonzero punishment in the probes.
Report a roster failure if one record cannot be evaluated.

For each b1 (SS40980) and b3 (SS45779) cross, separately estimate
the control cross minus intervention change of safe-side preference in
[10,40) seconds after the last training block relative to the second
baseline, as well as this change minus prior baseline drift. Use the
measured marker clock, check the nominal period clock, retain both
punishment sides and average their contrasts equally. Show a worst-case
radius for time at zero or uncovered probe time separately from the
estimated sampling standard error. The latter assumes independent flies
and does not cover cohort, cross or week effects. The two contrasts
share a control. A consistent deficit would motivate studying a motor
learning site. Side or clock reversals undermine this interpretation at
the selected delay. Neither direction identifies a tibial plasticity
rule or calibrates a flight controller. The published analysis is public,
so this is a secondary outcome, without a claim of blinding.

## Result on the 73 author-included XML records

[Run](https://github.com/TryDotAtwo/mukha/actions/runs/51996577339) ·
[Analysis](../../simplified_flight/motor_torque_intervention.py) ·
[Derived measurements](https://github.com/TryDotAtwo/mukha/releases/tag/passive-and-torque-20261226)

All 23 b1 (11 left, 12 right), 26 b3 (12 left, 14 right) and 24
control (12 left, 12 right) records were compatible. At the measured
clock, balanced changes were +0.30552 for the control, +0.77060 for
b1 and +0.55139 for b3. A positive deficit would favor the hypothesized
loss of retained change under intervention. Observed signs are negative.

| Cross | Control minus test | SE | Left | Right | Unresolved radius |
| --- | ---: | ---: | ---: | ---: | ---: |
| b1 | −0.46508 | 0.24351 | −0.66674 | −0.26342 | 0.00191 |
| b3 | −0.24586 | 0.24556 | −0.47761 | −0.01411 | 0.00225 |
| b1 with drift subtraction | −0.67568 | 0.40683 | −0.44018 | −0.91118 | 0.00419 |
| b3 with drift subtraction | −0.51083 | 0.38805 | −0.64787 | −0.37379 | 0.00498 |

The nominal timing contrasts also have negative signs. Sampling
uncertainty is much larger than unmapped time. The grouping is by
cross. Individual records are not days or independent laboratories,
and the author's annotations mention weeks with poor control learning.
No increase from removing a particular kinase can be inferred here.
The proposed deficit receives no support from this statistic. No
tibial synapse, motor sign or decay constant is set from these data.
