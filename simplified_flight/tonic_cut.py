"""Inductive first-spike cut for the actual tonic heating-cell adapter.

A superset of possible spikes from rest. Monotone relaxation of source
spacing includes any feedback that could shorten the isolated periods.
No fixed rates are imposed on the presynaptic spike trains.
"""
from functools import lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from .flight_reinforcement import ALLOCATIONS, AristaTonicProbe, SOURCE_STEADY_HZ, VP2
from .retinal_vertical import GRAPH_ID, published
from .thermal_access import PPL, MOTOR_BODIES, NONREFRACTORY_ID, NONREFRACTORY_ROW, cases
from .thermal_recruitment_boundary import A, B, GAP, REFRACTORY, UNIT, peak
from .thermal_relay_bound import TARGETS


@lru_cache(None)
def train_cap(spacing):
    return peak(1,spacing)['peak_mv_above_rest']


@lru_cache(None)
def finite_cap(length,spacing):
    """Largest voltage from one synapse after reset at each allowed age.

    An optimal train can be packed to regular spacing by unimodality.
    For fixed oldest age add all possible younger spikes. The envelope
    is the running maximum over the oldest age. Includes both endpoints.
    """
    age=np.arange(1,length+1)
    h=UNIT/3*(A**age-B**age)
    for j in range(spacing,length):
        h[j]+=h[j-spacing]
    return np.maximum.accumulate(h)


def earliest(kick,counts,intervals):
    # No recovery can be earned during the dead time. A kick deposited in
    # finish at t+R contributes A*kick at prepare t+R+1.
    asymptote=kick*A/(1-A)
    if not math.isfinite(asymptote) or asymptote<=GAP:
        raise ValueError('the operating thermometer needs a suprathreshold isolated tonic drive')
    horizon=math.ceil(math.log1p(-GAP/asymptote)/math.log(A))
    age=np.arange(1,horizon+1)
    allowed=asymptote*(1.-A**age)
    for source,n in counts:
        r=int(intervals[source])
        if r:
            allowed+=n*finite_cap(horizon,r)
    hit=np.flatnonzero(allowed>=GAP)
    # Even in a floating equality at the isolated horizon, the preceding
    # ticks alone establish this lower bound on the interval.
    first=int(age[hit[0]]) if hit.size else horizon
    return REFRACTORY+first


def solve(anat,raw,extra,kick_map):
    # Interval 0 denotes absence, hence no signal. Ordinary nonthermal
    # cells are allowed to fire at the maximum refractory rate immediately
    # upon becoming eligible. A distinguished row can emit on every tick.
    n=len(anat.ids)
    hot=np.array(sorted(kick_map),dtype=np.intp)
    forced=np.asarray(sorted(anat.lookup[b] for b in extra),dtype=np.intp)
    intervals=np.zeros(n,np.int64)
    intervals[forced]=REFRACTORY
    if NONREFRACTORY_ROW in forced:
        intervals[NONREFRACTORY_ROW]=1
    inputs={i:[(int(j),int(w)) for j,w in zip(anat.src[a:b],anat.weights[a:b],strict=True)]
            for i in hot for a,b in [anat.ptr[i:i+2]]}
    reset=np.array([earliest(kick_map[i],(),intervals) for i in hot])
    intervals[hot]=reset
    history=[]
    while True:
        # Feedback and self-inputs are included before a tighter exclusion.
        candidate=np.array([earliest(kick_map[i],inputs[i],intervals) for i in hot])
        changed=bool(np.any(candidate<intervals[hot]))
        intervals[hot]=np.minimum(candidate,intervals[hot])
        caps=np.zeros(n)
        for r in np.unique(intervals):
            if r>0:
                caps[intervals==r]=train_cap(int(r))
        incoming=raw@caps
        outside=intervals==0
        new=np.flatnonzero(outside & (incoming>=GAP))
        high=int(np.argmax(np.where(outside,incoming,-np.inf))) if outside.any() else None
        history.append(dict(eligible=int(np.count_nonzero(intervals)),
                            min_intervals=intervals[hot].tolist(),
                            candidate_count=len(new),
                            largest_excluded=None if high is None else
                               [int(anat.ids[high]),anat.kind[int(anat.ids[high])],float(incoming[high])]))
        if new.size==0 and not changed:
            break
        intervals[new]=REFRACTORY
        if NONREFRACTORY_ROW in new:
            intervals[NONREFRACTORY_ROW]=1
    # Certify the closed boundary a second way only at the controlling row.
    peak_source=[]
    if high is not None:
        lo,hi=anat.ptr[high:high+2]
        for j in range(int(lo),int(hi)):
            src=anat.src[j]
            if intervals[src]:
                contacts=int(anat.weights[j])
                peak_source.append((int(anat.ids[src]),contacts,contacts*float(caps[src])))
        if not math.fsum(z[2] for z in peak_source)<GAP:
            raise ArithmeticError('boundary not separated')
    hot_labels=[int(anat.ids[i]) for i in hot]
    recruited=set(int(x) for x in anat.ids[intervals>0])
    return dict(exogenous=sorted(extra),thermal_order=hot_labels,isolated_periods=reset.tolist(),
                max_kicks=[kick_map[i] for i in hot],history=history,
                eligible_count=len(recruited),additional=sorted(recruited-set(hot_labels)-extra),
                ppl=sorted(recruited.intersection(PPL)),relays=sorted(recruited.intersection(TARGETS)),
                motor=sorted(recruited.intersection(MOTOR_BODIES)),controlling_row=peak_source),intervals


def run(root,output):
    a,_,_,_=published(root)
    if a.ids[NONREFRACTORY_ROW]!=NONREFRACTORY_ID:
        raise ValueError('exceptional row changed')
    raw=csr_matrix((a.weights,a.src,a.ptr),shape=(len(a.ids),)*2,copy=False)
    sources=cases(a)
    upper=max(t for t,_ in SOURCE_STEADY_HZ)
    if any(t>=u or f>g for (t,f),(u,g) in zip(SOURCE_STEADY_HZ,SOURCE_STEADY_HZ[1:])):
        raise ValueError('nonmonotone thermal adapter')
    data={}
    vectors={}
    for allocation in ALLOCATIONS:
        adapter=AristaTonicProbe(a.ids,allocation=allocation)
        indices,kicks=adapter.project(0,upper,1)
        if set(map(int,a.ids[indices]))!=sources['warm']:
            raise ValueError('thermal input mismatch')
        for key,extra in [('alone',set()),('plus_view_and_leg',sources['postulated_view_and_leg'])]:
            name=allocation+'_'+key
            info,r=solve(a,raw,extra,dict(zip(indices,kicks.tolist(),strict=True)))
            data[name]=info
            vectors[name]=r
            rec={k:v for k,v in info.items() if k not in ('history','additional','controlling_row')}
            rec['first']=info['history'][0]
            rec['final']=info['history'][-1]
            rec['rounds']=len(info['history'])
            print('TONIC',name,json.dumps(rec),flush=True)
    result=dict(graph=GRAPH_ID,domain=SOURCE_STEADY_HZ,threshold_gap_mv=GAP,
                units='model mV and ticks',profile='optimistic pure point, all signs excitatory',
                cases=data,background=False,simulated=False)
    output.mkdir(exist_ok=True)
    (output/'tonic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'intervals.npz',ids=a.ids,**vectors)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
