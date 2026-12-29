"""Analytic paired response limits, no inference of animal parameters from a fit."""
from fractions import Fraction as Q
import json
import math
from pathlib import Path

from remote_work.hige_order_20261106.male_cns_artificial_profile_20261122 import GROUPS
from .thermal_escape_replay import DT_MS


# Yamada et al. 2024, 10.1113/JP285745, Methods and Fig. 2C,D.
SOURCE='https://doi.org/10.1113/JP285745'
RESUME=Q(150)
PAIR=Q('0.4')
PERIOD=Q(10)
OBSERVED=dict(n=6,first_depression_pct='54.7',first_sem_pct='8.5',
              ppr_increase_pct='91.4',ppr_sem_pct='16.6',resolution_pct='0.1')
BASE=Q(8,3)  # e > 1+1+1/2+1/6


def upper_exp_minus(z):
    # e^-z <= (3/8)^floor(z), sufficient to separate the published means.
    return 1/BASE**math.floor(z)


def rounded_summary():
    # Allow nearest-decimal rounding separately on both means and SEMs.
    x=OBSERVED
    pad=Q(x['resolution_pct'])/200
    mean_a=1-Q(x['first_depression_pct'])/100-pad
    mean_r=Q(x['ppr_increase_pct'])/100-pad
    se_a=Q(x['first_sem_pct'])/100+pad
    se_r=Q(x['ppr_sem_pct'])/100+pad
    return mean_a*mean_r-(x['n']-1)*se_a*se_r


def upward(x):
    return math.nextafter(float(x),math.inf)


def evaluate(group):
    tx,tc,tm,tr,u,eta,gain=map(lambda v:Q(str(v)),group)
    h=Q(str(DT_MS))/1000
    if not (min(tx,tc,tm,tr,gain,eta,h)>0 and 0<u<=1 and PERIOD>PAIR>0):
        raise ValueError('positive profile, isolated pulses')
    slope=(1+tx/h)*(gain/h)*eta
    # No extra firing between the probe pulses. Positive EPSC weights.
    a=1-upper_exp_minus((PERIOD-PAIR)/tr)
    b=1-upper_exp_minus(PAIR/tr)
    stationary=1/(a*b)
    residual=slope*tm*upper_exp_minus((RESUME-h)/tm)
    if residual>=1:
        raise ValueError('late mark not bounded away from one')
    # Any minute or pulse average obeys these bounds if the mark is
    # constant over the set, or negligible under the pinned profile.
    pinned=stationary/(1-residual)
    # Vary the lifetime freely, independently per contact. The direct
    # contrast below applies only to a matched first and second readout.
    t=RESUME-h
    z=1
    while z*BASE**z<BASE*slope*t:
        z+=1
    change=PAIR*z/(BASE*t)
    bound=(change/b + (1/b-a))/a
    measured=rounded_summary()
    return dict(group=list(map(float,group)),resource_recovery_s=float(tr),
        stationary_ratio_upper=upward(stationary),pinned_ratio_upper=upward(pinned),
        free_mark_tau=dict(slope_per_s=float(slope),split_z=z,
            absolute_normalized_change_upper=upward(change),
            matched_A_times_R_minus_one_upper=upward(bound),
            conditional_separation=bool(bound<measured)),
        stationary_cannot_reach_reported_mean=bool(stationary<1+
            (Q(OBSERVED['ppr_increase_pct'])-Q(OBSERVED['resolution_pct'])/2)/100))


def run():
    result=dict(source=SOURCE,protocol='Fig 2C-D gamma KC to MBON-gamma1pedc',
        paired_interval_s=float(PAIR),set_period_s=60,between_trials_s=int(PERIOD),
        earliest_observation_s=int(RESUME),window_min=[3,4],published=OBSERVED,
        observed_A_times_R_minus_one_lower=math.nextafter(float(rounded_summary()),-math.inf),
        matched_product_requires_same_readout_units=True,
        assumptions=['one identical presynaptic event per probe per recruited unit',
                     'no intervening release, no new induction after pairing',
                     'nonnegative additive EPSCs proportional to release, resolved pulses',
                     'baseline unmarked, same recruitment and operator at both pulses'],
        claims=['stationary multiplicative memory across each minute set',
                'free lifetime only for matched first/second readouts'],
        fitted=False,physiology_validated=False,groups=[evaluate(g) for g in GROUPS])
    Path('paired-response.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print('PAIRED_RESPONSE',json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    run()
