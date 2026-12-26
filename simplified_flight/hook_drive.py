"""Optimistic finite-history envelopes for kinematically permitted spikes."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from numba import njit
import numpy as np

from .leg_sources import (CLOCK,LABELS,RESPONSE,SIGNS,conditional,profile,fetch,read_archive,
                          GRAPH_ID,published,motor_roster,annotation,depolarization)
from .thermal_escape_replay import A,B,C,DELAY,REFRACTORY,THRESHOLD,REST
from .thermal_access import NONREFRACTORY_ID


@njit
def envelope(ticks,impulse,n,spacing,delay):
    # Each voltage tick has its own optimizer. Do not report these maxima
    # as one realizable train. No assumption about a preferred phase.
    pred=np.empty(len(ticks),np.int64)
    j=0
    for i in range(len(ticks)):
        while j<i and ticks[j]+spacing<=ticks[i]: j+=1
        pred[i]=j
    result=np.zeros(n)
    best=np.zeros(len(ticks)+1)
    used=0
    for t in range(delay+1,n):
        while used<len(ticks) and ticks[used]+delay<t: used+=1
        for i in range(used):
            best[i+1]=max(best[i],best[pred[i]]+impulse[t-delay-ticks[i]])
        result[t]=best[used]
    return result


def analyze(a,pool,afferent,unit,gain,body,ev,dt):
    n=len(body)-1
    if not np.array_equal(body[:,0],np.arange(n+1)): raise ValueError('body time')
    # The latest causal difference is sample t minus sample t-1. Tick
    # zero has no preceding observation, covered by the unrestricted bound.
    velocity=np.r_[0.,np.degrees(np.diff(body[:-1,3]))/dt]
    lag=np.arange(n)
    h=C*(A**lag-B**lag)/(A-B)
    masks=dict(any_tick=np.ones(n,bool),moving=velocity!=0,extension=velocity>0,
               flexion=velocity<0,author_ext=velocity>50,author_flex=velocity<-50)
    bounds={k:envelope(np.flatnonzero(mask),h,n,REFRACTORY+1,DELAY)*unit for k,mask in masks.items()}
    index=defaultdict(list)
    sources={x for y in pool for x,e,m in a.inputs(y)}
    for t,b in ev:
        if b in sources and t+DELAY<n: index[int(b)].append(t+DELAY)
    per={}
    for y in pool:
        current=np.zeros(n)
        positive=np.zeros(n)
        count=0
        for x,e,m in a.inputs(y):
            if x in afferent:
                count+=m
                continue
            if x not in index: continue
            w=gain[a.lookup[x]]*m
            current[index[x]]+=w
            if w>0: positive[index[x]]+=w
        direct=depolarization(current)
        no_inhib=depolarization(positive)
        per[y]=dict(contacts=count,
            upper={k:float(np.max(direct+count*v)) for k,v in bounds.items()},
            no_inhib={k:float(np.max(no_inhib+count*v)) for k,v in bounds.items()})
    return dict(deg_s=[float(velocity.min()),float(velocity.max())],
                active_ticks={k:int(v.sum()) for k,v in masks.items()},motor=per)


def run(root,out):
    a,_,_,_=published(root)
    roster=motor_roster(a,'R')
    fetch(CLOCK,LABELS,root)
    spec,_,labels,_=conditional(root,a,root)
    group={b for b,r in annotation(root).items() if r['rootSide']=='R' and a.kind[b]=='SNpp39'}
    if not group or NONREFRACTORY_ID in group: raise ValueError('unresolved sensor interval')
    pool=[y for y in roster['accessory']+roster['main'] if any(x in group for x,e,m in a.inputs(y))]
    if not pool: raise ValueError('no direct targets')
    reports={}
    for source in (RESPONSE,SIGNS):
        with read_archive(source) as archive:
            for name in sorted(x for x in archive.namelist() if x.endswith('/response.json')):
                meta=json.loads(archive.read(name))
                if meta['graph']!=GRAPH_ID or meta['induction'] or meta['profile']!=spec:
                    raise ValueError('wrong reference')
                key=meta['condition']
                with np.load(BytesIO(archive.read(name[:-4]+'npz'))) as z:
                    gain=(z['effective_point_mv_per_contact'] if source==SIGNS
                          else profile(spec,labels,key.split('-',1)[1]))
                    for k in meta['episodes']:
                        events=z[k+'_events']
                        if np.isin(events[:,1],pool).any(): raise ValueError('unexpected response')
                        reports[key+'_'+k]=analyze(a,pool,group,spec['weight_mv_per_contact'],
                            gain,z[k+'_body'],events,meta['dt_s'])
                    # Same occluded brain also has a second measured posture.
                    for k in z.files:
                        if k.endswith('_control_body'):
                            reports[key+'_'+k]=analyze(a,pool,group,spec['weight_mv_per_contact'],
                                gain,z[k],z['blind_events'],meta['dt_s'])
    m=next(iter(reports.values()))['active_ticks']
    print('HOOK_SUPPORT',sorted(group),len(reports),
          {k:max(r['active_ticks'][k] for r in reports.values()) for k in m},
          min(r['deg_s'][0] for r in reports.values()),max(r['deg_s'][1] for r in reports.values()))
    for y in pool:
        rows=[r['motor'][y] for r in reports.values()]
        print('HOOK_TO',y,rows[0]['contacts'],
              {field:{k:round(max(r[field][k] for r in rows),6) for k in m}
               for field in ('upper','no_inhib')},flush=True)
    out.mkdir(exist_ok=True)
    result=dict(graph=GRAPH_ID,afferents=sorted(group),sources=[RESPONSE,SIGNS],results=reports,
                targets=pool,threshold_mv=THRESHOLD,minimum_isi=REFRACTORY+1,
                scope='first spike from direct inputs on recorded histories, no induced reflex')
    (out/'hook.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp: run(Path(tmp),Path('vertical'))
