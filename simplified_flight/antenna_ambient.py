"""Test fixed ambient thermosensory drive on anatomical rows of the signed episode."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .flight_reinforcement import AristaTonicProbe
from .kc_lateral import advance, schedules, bind, LocalFeedback
from .teacher_inputs import layout, records, family
from .thermal_escape_replay import DELAY,DT_MS,REST,GRAPH


# Use release taxonomy, independent of whether any of the cells ever fired.
CLASSES=('ALPN','ALLN','ALIN','ALON','olfactory','hygrosensory','thermosensory')


def anatomy(graph):
    ids,ptr,src,w,kinds,u,cls=layout(graph,with_classes=True)
    n=len(ids)
    groups=defaultdict(list)
    for i,(name,c) in enumerate(zip(kinds,cls,strict=True)):
        if (name or '').startswith('KC'):
            groups[family(name)].append(i)
        elif name in ('PPL101','APL','TRN_VP2'):
            groups[name].append(i)
        elif c in CLASSES:
            groups[c].append(i)
    groups={k:np.array(v,dtype=np.int64) for k,v in groups.items()}
    cells=np.sort(np.concatenate(list(groups.values())))
    inside=np.zeros(n,bool)
    inside[cells]=True
    apl=np.zeros(n,bool)
    apl[groups['APL']]=True
    edges=np.concatenate([np.arange(ptr[y],ptr[y+1],dtype=np.int64) for y in cells])
    pre=src[edges].astype(np.int64)
    post=np.repeat(cells,np.diff(ptr)[cells].astype(np.intp))
    if np.any(np.diff(post*n+pre)<=0):
        raise ValueError('expected ordered, coalesced target rows')
    order=np.argsort(pre,kind='stable')
    jump=u[pre]*w[edges]
    incoming=SimpleNamespace(ids=ids,ptr=ptr,src=src,weights=w,
                              kind=dict(zip(map(int,ids),kinds)))
    return SimpleNamespace(ids=ids,u=u,inside=inside,cells=cells,groups=groups,
             apl=apl,kinds=kinds,incoming=incoming,lookup={int(b):i for i,b in enumerate(ids)},
             offsets=np.r_[0,np.cumsum(np.bincount(pre,minlength=n))],dst=post[order],
             weight={'point':jump[order],'spatial':np.where(apl[pre]|apl[post],0.,jump)[order]},
             internal_edges=int(inside[pre].sum()),contacts=int(w[edges].sum()))


def simulate(a,mode,row,times,assembly,thermal,external,*,vp2='network',singleton=None):
    if vp2 not in ('network','isolated','first'):
        raise ValueError('unrecognized diagnostic')
    if singleton is not None and vp2!='first':
        raise ValueError('singleton requires the first-wave intervention')
    full=thermal and external and vp2=='network'
    first_wave=None
    feedback=LocalFeedback(assembly,a.u) if mode=='spatial' else None
    cells=a.cells[~a.apl[a.cells]] if feedback else a.cells
    aff,kicks=AristaTonicProbe(a.ids,allocation='per_arista').project(
        0,row['context']['heat'][1],len(times))
    if not np.array_equal(aff,a.groups['TRN_VP2']):
        raise ValueError('wrong sensory owner')
    teachers=a.groups['PPL101']
    monitor=[row['monitor'].index(int(b)) for b in a.ids[teachers]]
    n=len(a.ids)
    v=np.full(n,REST)
    g=np.zeros(n)
    inbox=np.zeros(n)
    ready=np.zeros(n,np.int64)
    queue=[np.empty(0,np.int64) for _ in range(DELAY)]
    counts=np.zeros(n,np.int64)
    firsts=np.full(n,len(times),np.int64)
    first=None
    diff=0
    report_indices=set(np.concatenate((teachers,aff)))
    observed={int(a.ids[i]):[] for i in sorted(report_indices)}
    for t,(expected,boundary) in enumerate(times):
        arrived=queue[t%DELAY]
        inbox.fill(0.)
        if feedback is not None:
            feedback.advance(t,arrived,inbox)
        fired=advance(t,arrived,a.offsets,a.dst,a.weight[mode],cells,v,g,ready,inbox)
        if vp2!='network':
            # The inbox has entered g but has yet to be used at a threshold.
            # Keep the same physical stimulus, clock and spike/reset dynamics.
            g[aff]=0.
        if thermal:
            # Physical stimulation is added after threshold; newly fired
            # cells are already in reset in this version of the point step.
            active=t>=ready[aff]
            v[aff[active]]+=kicks[active]
        if not np.array_equal(fired,expected):
            dropped=np.setdiff1d(expected,fired,assume_unique=True)
            added=np.setdiff1d(fired,expected,assume_unique=True)
            if first is None:
                first=dict(tick=t,lost=a.ids[dropped].tolist(),added=a.ids[added].tolist())
                if full:
                    raise ArithmeticError((mode,'event',first))
            diff+=len(dropped)+len(added)
        if full and not np.array_equal(v[teachers],row['volts'][t,monitor]):
            raise ArithmeticError((mode,t,'PPL101 voltage',v[teachers],row['volts'][t,monitor]))
        counts[fired]+=1
        firsts[fired]=np.minimum(firsts[fired],t)
        for j in report_indices.intersection(fired):
            observed[int(a.ids[j])].append(t)
        forward=fired
        if vp2=='first' and first_wave is not None:
            forward=fired[~np.isin(fired,aff)]
        elif vp2!='network' and first_wave is None and set(aff).intersection(fired):
            first_wave=t
            if singleton is not None:
                if singleton not in aff or singleton not in fired:
                    raise ValueError('not a first-wave afferent')
                forward=fired[(~np.isin(fired,aff))|(fired==singleton)]
        queue[t%DELAY]=np.sort(np.concatenate((boundary,forward))) if external else forward
    stats={}
    for role,ix in sorted(a.groups.items()):
        t=int(firsts[ix].min())
        stats[role]=dict(cells=len(ix),active=int(np.sum(counts[ix]>0)),
                    spikes=int(counts[ix].sum()),first_tick=t if t<len(times) else None,
                    first_bodies=a.ids[ix[firsts[ix]==t]].tolist() if t<len(times) else [])
    detail={} if vp2=='network' else dict(VP2_rule=vp2,first_VP2_emission=first_wave)
    return dict(thermal=thermal,recorded_exterior=external,**detail,
                first_difference=first,symmetric_event_difference=diff,
                spike_count=int(counts.sum()),VP2_and_PPL101=observed,
                PPL101_voltage_samples_matched=len(teachers)*len(times) if full else None,
                groups=stats)


def run(root,graph,mapping):
    a=anatomy(graph)
    rows=records(root,json.loads(Path('tools/publish/local_session_20261229.json').read_text()))
    result=dict(graph=GRAPH,dt_ms=DT_MS,cells=len(a.cells),target_pairs=len(a.dst),
                internal_pairs=a.internal_edges,target_contacts=a.contacts,
                ambient_C=rows['point']['context']['heat'][1],
                full_graph_intervention=False,physiology_pass=False)
    for mode,row in rows.items():
        stimuli=schedules(a,row)
        mapping_data=bind(a.incoming,mapping) if mode=='spatial' else None
        result[mode]={}
        for name,thermal,external in [('intact',True,True),('without_drive',False,True),
                                      ('drive_alone',True,False)]:
            result[mode][name]=simulate(a,mode,row,stimuli,mapping_data,thermal,external)
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
