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
