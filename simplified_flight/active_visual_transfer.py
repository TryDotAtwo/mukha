"""Conditional full-graph equivalence up to the first changed spike.

Re-evaluate the complete set of bodies touched by a replacement and its
external input. Until the first different event, outside point histories are
identical by induction. Do not extrapolate beyond that event.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from .lamina_ort import LaminaOrt
from .retinal_vertical import ARMS,GRAPH_ID,PARAMETERS,compact_path,published
from .thermal_event_clock import events
from .thermal_withdrawal import conditional,profile
from .thermal_escape_replay import A,B,C,DELAY,REFRACTORY,REST,RESET,THRESHOLD,DT_MS
from .thermal_access import NONREFRACTORY_ID
from .flight_reinforcement import VP2


def layouts(a,paths,retina,*,extend=(),monitor=()):
    rows=compact_path(paths)+list(extend)
    ids=sorted(set(monitor)|set(map(int,retina))|{i for _,edges,_ in rows for x,y,n in edges for i in (x,y)})
    pos={b:i for i,b in enumerate(ids)}
    if any(b in pos for _,b,_ in VP2):
        raise ValueError('outside drive enters the recomputation set')
    active=np.array([pos[int(b)] for b in retina])
    operators=[]
    removed=set()
    for role,edges,rev in rows:
        for x,y,n in edges:
            if (x,y) in removed:
                raise ValueError('duplicate transmission')
            removed.add((x,y))
        src,dst,n=np.array([(pos[x],pos[y],n) for x,y,n in edges]).T
        operators.append((role,src,dst,n,rev))
    ptr=csr_matrix((a.weights,a.src,a.ptr),shape=(len(a.ids),len(a.ids)),copy=False)
    subset=ptr[[a.lookup[i] for i in ids]].tocsc()
    if not subset.has_canonical_format:
        raise ValueError('source order')
    excluded=np.zeros(subset.nnz,bool)
    for role,src,dst,weights,rev in operators:
        for i,j,n in zip(src,dst,weights,strict=True):
            p=a.lookup[ids[i]]
            lo,hi=subset.indptr[p:p+2]
            k=lo+np.searchsorted(subset.indices[lo:hi],j)
            if k>=hi or subset.indices[k]!=j or subset.data[k]!=n or excluded[k]:
                raise ValueError('missing or multiply owned pair')
            excluded[k]=True
    return ids,pos,active,operators,subset,excluded


def deliveries(a,local,gain,record,stop,ids,pos):
    subset,excluded=local
    ref={}
    # Only index sources that fired. Per destination use increasing graph order.
    spike_by_source={}
    for t,b in record:
        if b in pos:
            ref.setdefault(int(t),[]).append(pos[b])
        if t+DELAY<stop:
            spike_by_source.setdefault(a.lookup[int(b)],[]).append(t+DELAY)
    incoming=np.zeros((stop,len(ids)),np.float64)
    removed_events=[]
    for s in sorted(spike_by_source):
        if not gain[s]:
            continue
        p,q=subset.indptr[s:s+2]
        dst=subset.indices[p:q]
        keep=~excluded[p:q]
        if not keep.all():
            removed_events.append(int(a.ids[s]))
        for t in spike_by_source[s]:
            incoming[t,dst[keep]]+=subset.data[p:q][keep]*gain[s]
    return ref,incoming,removed_events


def trial(ids,optic,operators,ref,arrivals,drive,hold,begin,*,rates=None,history=None):
    state=[]
    columns={'receptors':optic}
    for role,src,dst,weights,rev in operators:
        scale=(rates or {}).get(role,PARAMETERS['max_rate_per_contact_ms'])
        owner=LaminaOrt(src,dst,weights,dt_ms=DT_MS,delay_ticks=DELAY,
                        baseline_pre_mv=REST,release_midpoint_mv=REST,
                        **{**PARAMETERS,'chloride_mv':rev,'max_rate_per_contact_ms':scale})
        columns[role]=owner.target_indices
        state.append((owner,owner.baseline_delta_mv(np.full(len(owner.target_indices),REST))))
    v=np.full(len(ids),REST)
    g=np.zeros_like(v)
    refractory=np.array([0 if b==NONREFRACTORY_ID else REFRACTORY for b in ids])
    ready=np.zeros(len(v),np.int64)
    near=np.full(len(v),-np.inf)
    witnesses=[]
    hits=0
    for t,arrival in enumerate(arrivals):
        allowed=t>=ready
        h=REST+A*(v-REST)+C*g
        if history is not None:
            watch,record=history
            record[t]=h[watch]
        fired=allowed&(h>THRESHOLD)
        if not np.isfinite(h).all():
            raise ArithmeticError('nonfinite state')
        target=ref.get(t,[])
        actual=np.flatnonzero(fired).tolist()
        hits+=len(actual)
        expected=set(target)
        diff=expected^set(actual)
        if diff:
            for j in sorted(diff):
                witnesses.append(dict(tick=t,body=ids[j],archived=j in expected,
                                   changed_to=j in actual,prepare_mv=float(h[j])))
            break
        near=np.maximum(near,h)
        h[~allowed]=v[~allowed]
        g[allowed]=B*g[allowed]+arrival[allowed]
        if t>=begin:
            ind=(t-begin)//hold
            use=allowed[optic]
            h[optic[use]]+=drive[ind,use]
        v=h.copy()
        for owner,tonic in reversed(state):
            dst=owner.target_indices
            d=owner.advance(t,h[owner.source_indices],h[dst])-tonic
            v[dst]+=d*allowed[dst]
        v[fired]=RESET
        g[fired]=0.
        ready[fired]=t+refractory[fired]
    peaks={name:float(near[j].max()) for name,j in columns.items()}
    return dict(last_checked=t,first_difference=witnesses,spikes=hits,peak_mv=peaks),near,v,columns


def run(root,folder,out,arm):
    if arm not in ('warm','sham'):
        raise ValueError(arm)
    a,vision,paths,_=published(root)
    spec,_,labels,lock=conditional(folder,a,root)
    d=json.loads((folder/'withdrawal.json').read_text())
    r=json.loads((folder/'rays.json').read_text())
    if d['graph']!=GRAPH_ID or d['chemistry']!=lock or r['graph']!=GRAPH_ID or d['dt_s']!=DT_MS/1000:
        raise ValueError('incompatible histories')
    hold=r['held_ticks']
    with np.load(folder/'mcns.npz') as z:
        retina=z['retina']
        if not np.array_equal(retina,vision.body_ids):
            raise ValueError('photoreceptor order')
        stimuli={k:z[k+'_drive'] for k in ARMS}
    if np.any(stimuli['zero']):
        raise ValueError('neutral baseline')
    change=np.logical_or.reduce([(v!=0).any(1) for v in stimuli.values()])
    fork=int(np.flatnonzero(change)[0])
    drives={k:v[fork:] for k,v in stimuli.items()}
    begin,end=d['start'],d['end']
    if (len(change)-fork)*hold<end-begin:
        raise ValueError('insufficient movie')
    ids,pos,active,operators,subset,excluded=layouts(a,paths,retina)
    result=dict(graph=GRAPH_ID,arm=arm,start=begin,end=end,movie_start_index=fork,held_ticks=hold,
                accepted_rows=len(ids),replaced=int(excluded.sum()),sensitivity={})
    print('EYE_SCOPE',arm,len(ids),int(excluded.sum()),fork,hold,
          {k:float(abs(y[:(end-begin+hold-1)//hold]).max()) for k,y in drives.items()},flush=True)
    arrays={'body':np.array(ids)}
    with np.load(folder/'withdrawal.npz') as f:
        for key in spec['variants']:
            t=perf_counter()
            source=events(f,key,arm)
            ref,arrival,removed=deliveries(a,(subset,excluded),profile(spec,labels,key),
                                           source,end,ids,pos)
            print('EYE_PARENT',key,'record',len(source),'spikes in rows',sum(map(len,ref.values())),
                  'changed outputs',len(removed),'inputs',np.count_nonzero(arrival),flush=True)
            rows={}
            for k,drive in drives.items():
                row,peaks,v,groups=trial(ids,active,operators,ref,arrival,drive,hold,begin)
                rows[k]=row
                arrays[key+'_'+k+'_peak']=peaks
                arrays[key+'_'+k+'_end']=v
                if k=='zero':
                    zero=v
                elif not row['first_difference'] and not rows['zero']['first_difference']:
                    row['endpoint_change_mv']={n:float(abs(v[j]-zero[j]).max()) for n,j in groups.items()}
                print('EYE_COMPARE',key,arm,k,json.dumps(row),flush=True)
            result['sensitivity'][key]=dict(trials=rows,archived_spikes=sum(map(len,ref.values())),
                replaced_active=removed,actual_input_count=int(np.count_nonzero(arrival)))
            print('REGION_TIME',key,perf_counter()-t,flush=True)
            del arrival
    out.mkdir(exist_ok=True)
    (out/(arm+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/(arm+'.npz'),**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'),os.environ['BACKGROUND'])
