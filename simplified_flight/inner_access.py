"""Whole-CSR first-spike cuts for recorded R8y images and the tonic heater.

This is a static proof over all allowed sequences. No brain integration,
selection of responsive cells, policy training or fixed sequence fitting.
"""
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from .flight_reinforcement import ALLOCATIONS, AristaTonicProbe, SOURCE_STEADY_HZ
from .flight_vision import _RGB_COEFFICIENTS
from .inner_chain import A, DELAY, DT, GRADED_PARAMETERS, REST, THRESHOLD, chain, quiet_cap
from .r8_panel_vision import PANEL_GAIN_MV
from .resident_pilot import MOTOR_BODIES, RIGHT_KNEE_AFFERENT_BODY
from .retinal_vertical import ARMS, GRAPH_ID, published
from .thermal_access import NONREFRACTORY_ID, NONREFRACTORY_ROW, PPL
from .thermal_recruitment_boundary import A as POINT_A, GAP, REFRACTORY
from .tonic_cut import earliest, train_cap


def stimulus(a,route,folder):
    with np.load(folder/'inner.npz',allow_pickle=False) as f:
        poses=f['poses'].tolist()
        if tuple(f['arm'])!=ARMS:
            raise ValueError('optical trials')
        mask=np.isin(f['body'],list(route))
        if not np.array_equal(mask,f['family']=='R8y'):
            raise ValueError('different receptor assignments')
        eye=f['body'][mask]
        y=f['radiance'][:,:,:,mask]@np.array(_RGB_COEFFICIENTS)
        drive=PANEL_GAIN_MV*(y-y[poses.index('original'),0,0])
    with np.load(folder/'mi_chain.npz',allow_pickle=False) as f:
        if set(f['camera_bodies'])!=set(eye):
            raise ValueError('replayed population')
        demonstrated=f['body'][f['spikes'].sum(0)>0]
    kicks=np.zeros(len(a.ids))
    for b,u in zip(eye,drive.max((0,1,2)),strict=True):
        kicks[a.lookup[int(b)]]=max(0.,float(u))
    for allocation in ALLOCATIONS:
        probe=AristaTonicProbe(a.ids,allocation=allocation)
        cols,top=probe.project(0,max(t for t,_ in SOURCE_STEADY_HZ),1)
        if np.isin(eye,a.ids[cols]).any():
            raise ValueError('external sources overlap')
        kicks[cols]=np.maximum(kicks[cols],top)
    return kicks,set(int(x) for x in demonstrated),set(map(int,eye))|set(map(int,a.ids[cols]))


def graded_upper(a,stages):
    """The nonnegative ordinary envelope can be taken outside both shunts."""
    first,second=stages
    profile=GRADED_PARAMETERS
    b1,_=quiet_cap(first,dict.fromkeys((x for x,y,e,n in first),1.),profile)
    relay=np.array([a.lookup[x] for x in b1])
    base=np.zeros(len(a.ids))
    base[relay]=list(b1.values())
    def upper(point):
        value=base.copy()
        release={x:.5+.5*math.tanh(.5*(point[a.lookup[x]]+A*h)/profile['rise_mv'])
                 for x,h in b1.items()}
        b2,_=quiet_cap(second,release,profile)
        for x,h in b2.items():
            value[a.lookup[x]]=h
        return value
    return upper


def close(a,stages,kicks,forced,monitors):
    counts=a.weights
    if stages:
        removed=np.array([e for stage in stages for x,y,e,n in stage],dtype=np.int64)
        if len(removed)!=len(np.unique(removed)):
            raise ValueError('duplicate graded ownership')
        counts=counts.copy()
        counts[removed]=0
        grade=graded_upper(a,stages)
    else:
        removed=[]
        grade=np.zeros_like
    ptr,src=a.ptr,a.src
    n=len(a.ids)
    raw=csr_matrix((counts,src,ptr),shape=(n,n),copy=False)
    # Exact conditional stimulus upper bound over arbitrary movie order.
    # Use the prepare phase, before deposition of the new drive.
    external=kicks*(A/(1.-A))
    driven=np.flatnonzero(external>GAP)
    if any(a.kind[int(a.ids[j])] not in ('TRN_VP2','R8y') for j in driven):
        raise ValueError('unsupported source reset')
    intervals=np.zeros(n,np.int64)
    intervals[[a.lookup[b] for b in forced]]=REFRACTORY
    rows={j:[(int(x),int(w)) for x,w in zip(src[p:q],counts[p:q],strict=True) if w]
          for j in driven for p,q in [ptr[j:j+2]]}
    for j in driven:
        intervals[j]=earliest(kicks[j],(),intervals)
    growth=[]
    while True:
        proposed=np.array([earliest(kicks[j],rows[j],intervals) for j in driven])
        changed=np.any(proposed<intervals[driven])
        intervals[driven]=np.minimum(intervals[driven],proposed)
        rate=np.zeros(n)
        for r in np.unique(intervals):
            if r:
                rate[intervals==r]=train_cap(int(r))
        ordinary=raw@rate
        graded=grade(ordinary)
        high=external+ordinary+A*graded
        new=np.flatnonzero((intervals==0)&(high>=GAP))
        growth.append([int(np.count_nonzero(intervals)),int(len(new))])
        if not new.size and not changed:
            break
        intervals[new]=REFRACTORY
        if NONREFRACTORY_ROW in new:
            intervals[NONREFRACTORY_ROW]=1

    def explain(v):
        p,q=ptr[v:v+2]
        links=[(int(a.ids[src[e]]),e,int(counts[e]),float(rate[src[e]]*counts[e]))
               for e in range(int(p),int(q)) if intervals[src[e]] and counts[e]]
        body=int(a.ids[v])
        return dict(body=body,kind=a.kind[body],contact_path_mv=float(ordinary[v]),
                    prepared_external_mv=float(external[v]),prepared_graded_mv=float(A*graded[v]),
                    total_upper_mv=float(high[v]),links=links)
    excluded=intervals==0
    controlling=explain(int(np.argmax(np.where(excluded,high,-np.inf)))) if excluded.any() else None
    if controlling and not (math.fsum(m[-1] for m in controlling['links'])+
            controlling['prepared_graded_mv']+controlling['prepared_external_mv']<GAP):
        raise ArithmeticError('unresolved cut at threshold')
    active=set(map(int,a.ids[intervals>0]))
    families=Counter(str(a.kind[b]) for b in active)
    report=dict(eligible_count=len(active),growth=growth,graded_pairs=len(removed),
        active_by_type=dict(families),outside_declared_sources=sorted(active-monitors-forced),
        teachers=sorted(active.intersection(PPL)),motors=sorted(active.intersection(MOTOR_BODIES)),
        controlling=controlling,forced=sorted(forced),
        output_bounds=[explain(a.lookup[b]) for b in (*PPL,*MOTOR_BODIES) if b not in active])
    return report,intervals,high


def run(root,folder,output):
    a,_,_,_=published(root)
    if not (POINT_A==A and GAP==THRESHOLD-REST and a.ids[NONREFRACTORY_ROW]==NONREFRACTORY_ID):
        raise ValueError('incompatible envelopes')
    _,layers,stages=chain(a)
    kicks,observed,source=stimulus(a,layers[0],folder)
    if not observed or not observed<=source:
        raise ValueError('unexpected regional first events')
    primary={RIGHT_KNEE_AFFERENT_BODY}
    result=dict(graph=GRAPH_ID,observed_input_spikers=sorted(observed),source_count=len(source),
                units='model mV at prepare',threshold_gap_mv=GAP,tick_ms=DT,delay=DELAY,
                scope='conditional bound from quiet, tonic heat, arbitrary recorded R8y frames and knee',
                cases={})
    arrays=dict(body=a.ids,external_kick=kicks)
    for name,layout in [('point',[]),('two_graded',stages)]:
        record,r,high=close(a,layout,kicks,primary,source)
        if any(not r[a.lookup[b]] for b in observed):
            raise ValueError('positive control lost a recorded input spiker')
        result['cases'][name]=record
        arrays[name+'_interval']=r
        arrays[name+'_upper']=high
        brief={k:v for k,v in record.items() if k in ('teachers','motors','eligible_count','graded_pairs')}
        brief['outside_count']=len(record['outside_declared_sources'])
        if record['controlling']:
            brief['limiting']={k:v for k,v in record['controlling'].items() if k!='links'}
        print('JOINT_CUT',name,json.dumps(brief),flush=True)
        for b in record['output_bounds']:
            print('OUTPUT_LIMIT',name,b['body'],b['total_upper_mv'])
    output.mkdir(exist_ok=True)
    (output/'joint_cut.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'joint_cut.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
