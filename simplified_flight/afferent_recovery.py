"""Tighten only undecided two-link routes, conditioning on the preceding reset.

A different maximizing sequence may be used per final voltage sample.
No simulation of a recurrent flight or selection of a sensory gain.
"""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from numba import njit

from .afferent_access import (A,B,C,REST,THRESHOLD,REFRACTORY,DELAY,GRAPH_ID,
    SUSTAINED,DT_MS,Topology,FlightVision,AristaTonicProbe,BASE,cap,chemistry,
    assign,depolarization,published,histories)


@njit
def predecessor(fixed,source_weight,h,delivered):
    """Latest allowed previous spike. -1 first only, -2 impossible.

    After a reset at s, the arrival buffer drops inputs up to s+R.
    Arrival at s+R is included and first affects voltage at s+R+1.
    """
    n=len(fixed)
    prev=np.full(n,-2,np.int64)
    for t in range(1,n):
        v=0.
        for j in range(t-1,-1,-1):
            age=t-j
            v+=fixed[j]*h[age]
            s=j-REFRACTORY
            if s>=0 and prev[s]!=-2:
                if REST+v+source_weight*delivered[age]>THRESHOLD:
                    prev[t]=s
                    break
        if prev[t]==-2 and REST+v+source_weight*delivered[max(0,t-DELAY)]>THRESHOLD:
            prev[t]=-1
    return prev


@njit
def envelope(prev,h):
    """Weighted interval scheduling. All earlier predecessors are relaxed in."""
    n=len(prev)
    out=np.zeros(n)
    best=np.zeros(n+1)
    for t in range(DELAY+1,n):
        for j in range(t-DELAY):
            value=best[j]
            if prev[j]>=-1:
                value=max(value,best[prev[j]+1]+h[t-DELAY-j])
            best[j+1]=value
        out[t]=best[t-DELAY]
    return out


def assess(a,top,heat,unit,meta,data,trial):
    n=trial['ticks']
    if meta['end_tick']!=n or top.owned!=meta['graded_pairs']:
        raise ValueError('different clock or topology')
    yset={int(a.ids[t]) for op in top.operators for t in op[1]}
    unknown=heat|yset|set(map(int,data['receptor_ids']))|set(map(int,a.ids[top.continuous]))
    times=defaultdict(list)
    for t,b in data['events']:
        times[int(b)].append(int(t))
    index={b:np.array(t,np.intp) for b,t in times.items()}
    bound=cap(n+DELAY)
    lag=np.arange(n)
    h=C*(A**lag-B**lag)/(A-B)
    def incoming(y,variable):
        fixed=np.zeros(n)
        weights={}
        for x,e,m in a.inputs(y):
            w=m*unit[a.lookup[x]]
            if not w:
                continue
            if x in variable:
                weights[x]=float(w)
            elif x in index:
                tt=index[x]+DELAY
                fixed[tt[tt<n]]+=w
        return fixed,weights

    out={}
    for category,summary in trial['interventions'].items():
        src=set(summary['sources'])
        result={}
        relays={}
        envelopes={}
        for body,info in summary['motors'].items():
            if info['with_one_relay']['first_not_excluded'] is None:
                continue
            y=int(body)
            if y in unknown or y in index:
                raise ValueError('unexpected motor input or emission')
            routes=set(info['allowed_relays'])
            base,weights=incoming(y,src|routes)
            v=depolarization(base)
            for x,w in weights.items():
                if w<=0:
                    continue
                if x in src:
                    v+=w*bound[:n]
                    continue
                if x not in envelopes:
                    detail=dict(kind=a.kind[x],baseline=len(times[x]))
                    if x in unknown:
                        envelopes[x]=bound[:n]
                        detail['status']='unmodeled drive, permissive bound'
                    else:
                        current,ws=incoming(x,src)
                        exc=sum(max(0.,c) for c in ws.values())
                        pred=predecessor(current,exc,h,bound[DELAY:])
                        last=-1
                        for t in times[x]:
                            if pred[t]<last:
                                raise ArithmeticError(('recorded relay outside bound',x,t,int(pred[t]),last))
                            last=t
                        envelopes[x]=envelope(pred,h)
                        gaps=np.flatnonzero(pred>=0)
                        valid=np.flatnonzero(pred!=-2)
                        detail.update(status='reset constrained',source_weights=ws,
                              first_possible=int(valid[0]) if len(valid) else None,
                              minimum_isi_ticks=int(np.min(gaps-pred[gaps])) if len(gaps) else None,
                              max_unit_contribution=float(envelopes[x].max()))
                    relays[x]=detail
                v+=w*envelopes[x]
            hits=np.flatnonzero(v>THRESHOLD)
            result[y]=dict(old_upper_mv=info['with_one_relay']['max_mv'],
                           upper_mv=float(v.max()),tick=int(v.argmax()),weights=weights,
                           first_not_excluded=int(hits[0]) if len(hits) else None)
        if result:
            out[category]=dict(relays=relays,motors=result)
    return out


def run():
    parent=json.loads(Path('reports/afferent_access.json').read_text())
    if (parent['graph']!=GRAPH_ID or tuple(parent['parent'])!=SUSTAINED
        or parent['dt_ms']!=DT_MS or parent['spacing']!=REFRACTORY+1
        or parent['delay']!=DELAY or parent['threshold_mv']!=THRESHOLD):
        raise ValueError('incompatible recorded bound')
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,vision,paths,_=published(root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    heat,_=AristaTonicProbe(a.ids,allocation='per_arista').project(0,BASE,1)
    heat=set(map(int,a.ids[heat]))
    top=None
    records={}
    for meta,data in histories():
        if top is None:
            top=Topology(a,paths,vision,labels,on_path='relay',vertical='bilateral',
                         l2_return_to=list(map(int,data['receptor_ids'])))
        name=meta['name']
        records[name]=assess(a,top,heat,unit,meta,data,parent['histories'][name])
        print('RECHARGE',name,json.dumps(records[name],allow_nan=False),flush=True)
    Path('recharge.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
