"""100 s whole-cell voltage clamp with a finite pool and a spontaneous Gq clock."""
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

from .dark_gq import Proposals,RATE_PER_G,POOL
from .grouped_vistrans import BASAL, DT, LA, EPS, _SELECTION_ORDER
from .labelled_vistrans import _terms,_event
from .quantum_clamp import MICROVILLI,VM,NS,PA
from .absorbed_light_assay import SEED

SECONDS=100  # Chu et al. 2013, Fig. 1
CUTOFF=.5   # pA, their Mini Analysis criterion


@njit
def clamp(times,sites,slots,chem,na_i=8.,na_o=120.):
    """Schedule each occupied site's chemistry along its own clock."""
    order=np.argsort(sites,kind='mergesort')
    steps=round(SECONDS/DT)
    delta=np.zeros(steps+1,np.int64)
    accepted=np.zeros(len(order),np.bool_)
    activated=np.zeros(len(order),np.int64)
    plc=np.zeros(len(order),np.int64)
    openings=np.zeros(len(order),np.int64)
    charge=np.zeros(len(order))
    first=np.full(len(order),np.nan)
    i=0
    while i<len(order):
        j=i
        state=np.array(BASAL,dtype=np.int64)
        now=0.
        last=-1
        while True:
            incident=(i<len(order) and sites[order[i]]==sites[order[j]])
            end=times[order[i]] if incident else SECONDS
            if end<now:raise ArithmeticError('unordered proposals')
            while now<end:
                if (not incident and state[2]==0 and state[3]==0 and state[4]<2 and state[6]==0):
                    # No pigment, activated Gq, PLC or DAG pair. Calcium only.
                    break
                s,rates=_terms(state,VM,NS,0.,na_i,na_o)
                if s<0 or not math.isfinite(s) or min(rates)<0:
                    raise ArithmeticError('invalid chemistry')
                due=now-math.log1p(-chem.random())/(LA+s)
                stop=min(due,end)
                if state[6]:
                    if last<0:raise AssertionError('spontaneous opening without source')
                    charge[last]+=(stop-now)*state[6]*PA*1000
                now=stop
                if due>end:break
                residue=(1.-chem.random())*s
                if residue<=EPS:continue
                for m in range(len(_SELECTION_ORDER)):
                    residue-=rates[m]
                    if residue<=EPS:
                        code=_SELECTION_ORDER[m]
                        if code in (1,2,13):raise AssertionError('pigment in dark chemistry')
                        _event(state,code)
                        if code==3:plc[last]+=1
                        if code==9 or code==10:
                            delta[math.ceil(now/DT)]+=1 if code==9 else -1
                            if code==9:
                                if openings[last]==0:first[last]=now
                                openings[last]+=1
                        break
            if not incident:break
            q=order[i]
            if slots[q]<state[1]:
                _event(state,2)
                last=q
                accepted[q]=True
                activated[q]=state[2]
            now=end
            i+=1
    return delta,accepted,activated,plc,openings,charge,first


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    # Disjoint children from the original light / chemical children 0 and 1.
    source,reactions=np.random.SeedSequence(SEED).spawn(4)[2:]
    events=list(Proposals(MICROVILLI,RATE_PER_G,source).before(SECONDS))
    if not events:raise AssertionError('no G proposal')
    ts,site,slot=map(np.asarray,zip(*events))
    delta,active,ng,plc,opened,q,first=clamp(ts,site,slot,np.random.default_rng(reactions))
    channel=np.cumsum(delta)
    if channel.min()<0 or channel.max()>MICROVILLI*25:raise AssertionError('open count domain')
    p=PA*channel
    nonzero=p>=CUTOFF
    change=np.diff(np.r_[0,nonzero,0].astype(np.int8))
    start,stop=np.flatnonzero(change>0),np.flatnonzero(change<0)
    if not len(start) or ts[0]>start[0]*DT:raise AssertionError('missing or premature current')
    peaks=np.asarray([p[a:b].max() for a,b in zip(start,stop,strict=True)])
    count=np.bincount(site,minlength=MICROVILLI)
    singles=(count[site]==1)&active
    active_sites=len(np.unique(site[opened>0]))
    if np.any(first[opened>0]<ts[opened>0]) or np.any(ng[active]<1):
        raise AssertionError('chemical causality')
    np.savez_compressed(out/'gq_clamp.npz',time_s=ts,site=site,slot=slot,accepted=active,
        active_after=ng,plc=plc,openings=opened,charge_pA_ms=q,first_open_s=first,
        delta_channels=delta,start=start,stop=stop,peak_pA=peaks)
    summary=dict(seconds=SECONDS,seed=SEED,cell_sites=MICROVILLI,pool=POOL,vm_mv=VM,ns=NS,step_seconds=DT,
        proposed_per_molecule_s=RATE_PER_G,max_expected_cell_hz=RATE_PER_G*POOL*MICROVILLI,
        proposals=len(ts),unique_sites=int((count>0).sum()),accepted=int(active.sum()),
        plc_transitions=int(plc.sum()),channel_openings=int(opened.sum()),sites_that_opened=active_sites,
        single_proposal_accepted=int(singles.sum()),of_those_opened=int((singles&(opened>0)).sum()),
        peak_single_channel_pa=PA,threshold_pa=CUTOFF,excursions=len(start),excursion_hz=len(start)/SECONDS,
        threshold_duty=float(nonzero[:-1].mean()),excursion_mean_peak_pa=float(peaks.mean()),
        mean_duration_ms=float((stop-start).mean()*DT*1000),peak_pa=float(p.max()),
        charge_pa_ms=float(q.sum()),grid_charge_pa_ms=float(p[1:].sum()*DT*1000),
        fraction_needed_for_wt_scale=[x*SECONDS/len(start) for x in (2,3)],
        counts_attributed_to_last_accepted_per_site=True,detector_matched=False,
        baseline_from_dark_zero=True,biological_acceptance=False)
    (out/'gq_clamp.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('DARK_POOL',[(k,summary[k]) for k in list(summary)[7:17]],flush=True)
    print('DARK_TRP',[(k,summary[k]) for k in list(summary)[17:29]],flush=True)


if __name__=='__main__':run()
