"""Separate a pre-opening inequality from a finite whole-cell observation."""
from pathlib import Path
import json
import math
import numpy as np

from .gq_clamp import SEED,SECONDS,clamp,CUTOFF,PA
from .grouped_vistrans import EPS,DT


def bounds(na_i,na_o):
    cap=max(.00016,(.0795979*(na_i/8.)**3+11.)/
            (1000.+179.0952*(na_o/120.)**3*math.exp(39.60793*.070)))
    u=cap*3.3333333333
    return dict(na_i_max=na_i,na_o_min=na_o,ca_cap_uM=cap*1000.,
                probability_factor=1+11.5*u*u/(1+u*u))


def experiment(ts,site,slot,na_i,na_o,key):
    rng=np.random.default_rng(key)
    delta,accepted,_,plc,opened,charge,first=clamp(ts,site,slot,rng,na_i,na_o)
    p=PA*delta.cumsum()
    transitions=np.diff(np.r_[0,p>=CUTOFF,0].astype(np.int8))
    start,end=np.flatnonzero(transitions>0),np.flatnonzero(transitions<0)
    peaks=np.array([p[i:j].max() for i,j in zip(start,end,strict=True)])
    solo=(np.bincount(site)[site]==1)&accepted
    row=dict(na_i_mM=na_i,na_o_mM=na_o,
        activated=int(accepted.sum()),plc=int(plc.sum()),openings=int(opened.sum()),
        solo_trials=int(solo.sum()),solo_sites_opened=int((solo&(opened>0)).sum()),
        excursions=len(peaks),hz=len(peaks)/SECONDS,peak_pa_mean=float(peaks.mean()),
        mean_duration_ms=float((end-start).mean()*DT*1000),duty=float((p[:-1]>=CUTOFF).mean()),
        charge_pa_ms=float(charge.sum()))
    print('NA_CURRENT',row,flush=True)
    return row,dict(delta=delta,first_open=first,start=start,end=end,peaks=peaks,accepted=accepted)


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    with np.load('gq/gq_clamp.npz',allow_pickle=False) as parent:
        ts,site,slot=[parent[k] for k in ('time_s','site','slot')]
    limit=math.floor(.5/.00055353)
    bind=.00016*54198*(.5-limit*.00055353)
    if bind<=EPS or 9936*.00055353>5.5:raise AssertionError('branch cutoff could affect DAG or TRP')
    upper=bounds(20.,0.)
    pair=bounds(10.,80.)
    print('NA_CAP',upper,pair,bind,flush=True)
    # The current-condition RNGs are disjoint. Only proposals are paired.
    keys=np.random.SeedSequence(SEED).spawn(6)[4:]
    normal,a=experiment(ts,site,slot,10.,120.,keys[0])
    reduced,b=experiment(ts,site,slot,10.,80.,keys[1])
    ratios={k:reduced[k]/normal[k] for k in ('hz','peak_pa_mean','charge_pa_ms','duty','solo_sites_opened')}
    print('NA_RATIO',ratios,flush=True)
    info=dict(duration_s=SECONDS,dt_s=DT,all_solutions=upper,selected_solutions=pair,
              max_calmodulin=limit,min_binding=bind,chemical_streams='separate',
              input_proposals=len(ts),control=normal,lower_na=reduced,ratios=ratios,
              directions_only=dict(higher_frequency=ratios['hz']>1.,smaller_peak=ratios['peak_pa_mean']<1.),
              threshold_pA=CUTOFF,observed_detector_matched=False,biological_acceptance=False)
    (out/'sodium.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'sodium.npz',**{name+'_'+k:v for name,z in
                        [('normal',a),('lower_na',b)] for k,v in z.items()})


if __name__=='__main__':run()
