"""Necessary conditions on passive release, independent of any trained outcome."""
import json
import math
from pathlib import Path
import sys

from .live_gamma1 import GROUPS,H
from .yamada_pulses import DIGEST


# Published stimulation and observation protocol, seconds.
GAP=.400
PERIOD=10.
PAIRS=4
WRITE=60.+.3     # first KC pulse preceded the first pressure pulse
WAIT=150.
FIRST=(3,4)


def constants():
    # Use the slowest resource among contacts. The 9.6 s inter-pair
    # interval is also a lower bound on all gaps before first events.
    tr=max(float(g[3]) for g in GROUPS)
    if not 0<GAP<PERIOD or not 0<tr or any(not 0<g[4]<=1 for g in GROUPS):
        raise ValueError('invalid pool or protocol')
    r=1-math.exp(-(PERIOD-GAP)/tr)
    p=1-math.exp(-GAP/tr)
    # Keep an outward allowance if 1 - exp(-240) rounds to 1.
    r=math.nextafter(r,0.)
    p=math.nextafter(p,0.)
    # x <= 1+tau_x/h, c <= gain/h, hence an integral limit on
    # total mass deposited even with an infinite trace lifetime.
    M=max((1+float(tx)/H)*(float(gain)/H)*float(eta)*(WRITE+H)
          for tx,tc,tm,tr0,u,eta,gain in GROUPS)
    if M<1 or any(min(g)<=0 for g in GROUPS):
        raise ValueError('positive deposition assumption')
    # For m(t)=sum c_i exp(-t/tau_i), sum c_i <= M, concavity of
    # -x log x gives -t m'(t) <= m log(M/m). Multiply by exp(-m)
    # and use m exp(-m)<=1/e, -m log m <= 1/e in the positive part.
    inc=math.log1p(GAP/WAIT)*(1+math.log(M))/math.e
    return dict(resource_s=tr,r_min_before_first=r,baseline_ppr_min=p,
                total_mass=M,within_pair_exponential_max=inc,
                within_pair_monotone_mean_max=1/PAIRS,
                pair_gap_s=GAP,first_separation_s=PERIOD,pairs=PAIRS,wait_s=WAIT,
                deposition_interval_s=WRITE,step_s=H)


def moments(row,n,edge):
    # Sample covariance bound. The graph gives SEM=s/sqrt(n)
    # with sample SD using n-1. No assumed rank matching of the cells.
    x,y=row['first'],row['ppr']
    mean='mean_low' if edge else 'mean'
    scale='sem_high' if edge else 'sem'
    return x[mean]*y[mean]-(n-1)*x[scale]*y[scale]


def test_panel(panel):
    if panel['sha256']!=DIGEST or panel['panel']!='2C':
        raise ValueError('different reference')
    cfg=constants()
    r=cfg['r_min_before_first']
    p=cfg['baseline_ppr_min']
    n=panel['cells']
    rows={int(t):v for t,v in panel['plotted_mean_sem'].items() if int(t)>0}
    if not 1<=n or not set(FIRST)<=rows.keys():
        raise ValueError('missing time point or cell count')
    out={}
    for t,row in rows.items():
        modes={}
        for k,edge in [('centres',False),('stroke',True)]:
            high='mean_high' if edge else 'mean'
            x=row['first'][high]
            xp=moments(row,n,edge)
            # First amplitude X and normalized PPR Y share a denominator
            # in each cell. Baseline normalization can differ across cells.
            # A2/A1_baseline >= p*X*Y. For a matched set of first pulses,
            # A2/A1_baseline <= X + (mean delta + 1-r)/r.
            need=r*(p*xp-x)-(1-r)
            limits=dict(product_min=xp,first_max=x,
                        min_mean_within_pair_increment=need,
                        monotone_pairs_excluded=need>1/PAIRS,
                        passive_mixture_excluded=need>cfg['within_pair_exponential_max'])
            if t+1 in rows:
                # This comparison also permits a lone reference as the
                # denominator, provided the same amplitude defines X.
                nxt=rows[t+1]['first'][high]
                margin=r*p*xp-nxt
                limits.update(next_first_max=nxt,min_gap_to_next_first=margin,
                              monotone_across_sets_excluded=margin>0)
                if margin>0:
                    # For a candidate common recovery time T both r and
                    # p >= 1-exp(-gap/T). A necessary (loose) lower bound.
                    limits['necessary_recovery_s_if_only_pool_time_changes']=(
                        -GAP/math.log1p(-math.sqrt(nxt/xp)))
            modes[k]=limits
        out[t]=modes
    return dict(reference=panel['source'],constants=cfg,minutes=out,primary=FIRST,
        same_first_denominator=True,amplitude_linear=True,induction_off_in_probe=True,
        all_primary_across_sets_excluded=all(
            out[t]['stroke']['monotone_across_sets_excluded'] for t in FIRST),
        all_primary_mixtures_excluded_with_matched_pair_readout=all(
            out[t]['stroke']['passive_mixture_excluded'] for t in FIRST),
        biological_validation=False,flight_run=False)


if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:])
    result=test_panel(json.loads(source.read_text()))
    dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['constants'])
    for t in FIRST:
        print(t,result['minutes'][t])
    print('across_sets',[t for t,v in result['minutes'].items()
                         if v['stroke'].get('monotone_across_sets_excluded')])
