"""Conditional KC–APL dynamics with the surrounding point events held fixed.

Inputs are the archived traces, graph and spatial APL projection. A mask
is diagnostic only. It changes the fast contribution per contact, never
the recorded graph or the weights of the complementary contacts.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from numba import njit
import numpy as np
import pyarrow.parquet as pq

from .apl_cable import bind
from .apl_feedback import LocalFeedback
from .teacher_inputs import layout,records,family
from .thermal_escape_replay import (A,B,C,DELAY,DT_MS,GRAPH,GRAPH_MANIFEST,
    REFRACTORY,REST,RESET,THRESHOLD)


def contacts(graph, lookup, gamma, edge_key, weight):
    prior=json.loads(Path('reports/malecns_kc_lateral_contact_rois.json').read_text())
    matched=np.zeros_like(weight,dtype=np.int64)
    gl=np.zeros_like(matched)
    with ZipFile(graph) as z:
        def read(name,expected):
            b=z.read('data/derived/kc_synapse_locations_v1/'+name)
            if sha256(b).hexdigest()!=expected:
                raise ValueError('wrong KC input '+name)
            return b
        state=json.loads(read('progress.json',prior['extraction_progress_sha256']))
        if state['graph_manifest_sha256']!=GRAPH_MANIFEST:
            raise ValueError('different graph')
        for entry in state['chunks']:
            if not entry['rows']:
                continue
            tab=pq.read_table(BytesIO(read(entry['file'],entry['sha256'])),
                              columns=['body_pre','body_post','primary_post'])
            i=np.fromiter(map(lookup.__getitem__,tab['body_pre'].to_pylist()),np.int64)
            j=np.fromiter(map(lookup.__getitem__,tab['body_post'].to_pylist()),np.int64)
            key=j*len(gamma)+i
            at=np.searchsorted(edge_key,key)
            if not np.array_equal(edge_key[at],key):
                raise ValueError('contact absent from target rows')
            np.add.at(matched,at,1)
            inside=gamma[i]&gamma[j]&np.isin(tab['primary_post'].to_pylist(),['gL(L)','gL(R)'])
            np.add.at(gl,at[inside],1)
    if np.any(matched>weight) or np.any(gl>matched) or gl.sum()!=prior['gamma_to_gamma_gL']:
        raise ValueError('inconsistent counts')
    return matched,gl


def prepare(graph):
    ids,ptr,src,w,kinds,u=layout(graph)
    lookup={int(b):i for i,b in enumerate(ids)}
    n=len(ids)
    kc=np.array([(k or '').startswith('KC') for k in kinds])
    gamma=np.array([family(k or '')=='KCg' for k in kinds])
    apl=np.array([k=='APL' for k in kinds])
    ppl=np.array([k=='PPL101' for k in kinds])
    inside=kc|apl|ppl
    cells=np.flatnonzero(inside)
    indices=np.concatenate([np.arange(ptr[y],ptr[y+1],dtype=np.int64) for y in cells])
    pre=src[indices].astype(np.int64)
    post=np.repeat(cells, np.diff(ptr)[cells].astype(np.intp))
    weight=w[indices].astype(np.int64)
    if not np.array_equal(w[indices],weight) or np.any(weight<=0):
        raise ValueError('expected positive contact multiplicities')
    pair=post*n+pre
    if np.any(np.diff(pair)<=0):
        raise ValueError('noncanonical rows')
    target=kc[pre]&kc[post]
    gg=gamma[pre]&gamma[post]
    matched,gl=contacts(graph,lookup,gamma,pair,weight)
    if not np.array_equal(matched,weight*target):
        raise ValueError('KC pair counts did not reconcile')
    spatial=apl[pre]|apl[post]
    fast=(u[pre]>0.)
    masks={'gL':gl*fast,'all_gamma':weight*gg*fast,
           'KC_to_gamma':weight*kc[pre]*gamma[post]*fast}
    meta={}
    for name,r in masks.items():
        meta[name]=dict(contacts=int(r.sum()),pairs=int(np.sum(r>0)),
                        mixed_pairs=int(np.sum((r>0)&(r<weight))))
    meta.update(KC=int(kc.sum()),gamma=int(gamma.sum()),gamma_contacts=int(weight[gg].sum()),
                gL_contacts=int(gl.sum()),KC_contacts=int(matched.sum()))
    incoming=SimpleNamespace(ids=ids,ptr=ptr,src=src,weights=w,
                        kind={int(b):k for b,k in zip(ids,kinds)})
    order=np.argsort(pre,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(pre,minlength=n))]
    delivery={}
    for name,remove in [('native',0),*masks.items()]:
        # The same physical contact can contribute to only one route.
        values=(weight-remove)*u[pre]
        for mode in ('point','spatial'):
            row=values if mode=='point' else np.where(spatial,0.,values)
            delivery[mode,name]=row[order]
    return SimpleNamespace(ids=ids,lookup=lookup,kinds=kinds,u=u,kc=kc,gamma=gamma,
               apl=apl,ppl=ppl,inside=inside,cells=cells,incoming=incoming,offsets=offsets,
               destination=post[order],delivery=delivery,meta=meta)


@njit
def advance(t,arrived,offsets,dst,weight,cells,v,g,ready,inbox):
    for i in arrived:
        for j in range(offsets[i],offsets[i+1]):
            inbox[dst[j]]+=weight[j]
    emitted=np.empty(len(cells),np.int64)
    count=0
    for y in cells:
        if t>=ready[y]:
            v[y]=REST+A*(v[y]-REST)+C*g[y]
            if v[y]>THRESHOLD:
                emitted[count]=y
                count+=1
                v[y]=RESET
                g[y]=0.
                ready[y]=t+REFRACTORY
            else:
                g[y]=B*g[y]+inbox[y]
    return emitted[:count].copy()


def schedules(a,row):
    ticks=[[] for _ in row['volts']]
    for tick,b in row['events']:
        ticks[tick].append(a.lookup[int(b)])
    times=[np.array(sorted(i),np.int64) for i in ticks]
    if any(np.any(np.diff(x)<=0) for x in times):
        raise ValueError('nonbinary point train')
    return [(x[a.inside[x]],x[~a.inside[x]]) for x in times]


def simulate(a,mode,mask,row,stimuli,assembly,on_input=None):
    spatial=mode=='spatial'
    feedback=LocalFeedback(assembly,a.u) if spatial else None
    cells=a.cells[~a.apl[a.cells]] if spatial else a.cells
    watch=np.flatnonzero(a.ppl)
    monitor=[row['monitor'].index(int(b)) for b in a.ids[watch]]
    n=len(a.ids)
    v=np.full(n,REST)
    ready=np.zeros(n,np.int64)
    g=np.zeros(n)
    inbox=np.zeros(n)
    first=None
    queue=[np.empty(0,np.int64) for _ in range(DELAY)]
    counts=np.zeros(n,np.int64)
    firsts=np.full(n,len(stimuli),np.int64)
    trains={int(b):[] for b in a.ids[watch]}
    for t,(original,fixed) in enumerate(stimuli):
        arrived=queue[t%DELAY]
        inbox.fill(0.)
        if feedback is not None:
            feedback.advance(t,arrived,inbox)
        if on_input is not None:
            on_input(t,arrived,inbox,v,g)
        spikes=advance(t,arrived,a.offsets,a.destination,a.delivery[mode,mask],
                       cells,v,g,ready,inbox)
        if first is None and not np.array_equal(original,spikes):
            missing=np.setdiff1d(original,spikes)
            extra=np.setdiff1d(spikes,original)
            first=dict(tick=t,missing=a.ids[missing].tolist(),extra=a.ids[extra].tolist())
            if mask=='native':
                raise ArithmeticError((mode,'internal events',first))
        if mask=='native' and not np.array_equal(v[watch],row['volts'][t,monitor]):
            raise ArithmeticError((mode,t,'PPL101 voltage',v[watch],row['volts'][t,monitor]))
        queue[t%DELAY]=np.sort(np.concatenate((fixed,spikes)))
        counts[spikes]+=1
        firsts[spikes]=np.minimum(firsts[spikes],t)
        for i in spikes[a.ppl[spikes]]:
            trains[int(a.ids[i])].append(t)
    groups={family(a.kinds[i]) if a.kc[i] else a.kinds[i] for i in cells}
    result={}
    for key in sorted(groups):
        selected=np.array([i for i in cells if
                 (family(a.kinds[i]) if a.kc[i] else a.kinds[i])==key])
        e=int(firsts[selected].min())
        result[key]=dict(cells=len(selected),active=int(np.sum(counts[selected]>0)),
                         spikes=int(counts[selected].sum()),
                         first_tick=e if e<len(stimuli) else None,
                         first_bodies=a.ids[selected[firsts[selected]==e]].tolist()
                                        if e<len(stimuli) else [])
    out=dict(first_different_event=first,groups=result,PPL101_ticks=trains)
    if mask=='native':
        out.update(matched_PPL101_voltages=len(watch)*len(stimuli),
                   matched_internal_events=int(counts.sum()))
    return out


def run(root,graph,mapping,modes):
    manifest=json.loads(Path('tools/publish/local_session_20261229.json').read_text())
    rows=records(root,manifest)
    a=prepare(graph)
    for mode in modes:
        row=rows[mode]
        times=schedules(a,row)
        assembly=bind(a.incoming,mapping) if mode=='spatial' else None
        res=dict(graph=GRAPH,mode=mode,dt_ms=DT_MS,ticks=len(times),
                 constant_external_events=sum(len(x) for _,x in times),
                 anatomy=a.meta,intervention='remove positive point contribution',
                 feedback='internal only',biological_validation=False)
        for mask in ('native','gL','all_gamma'):
            res[mask]=simulate(a,mode,mask,row,times,assembly)
        yield res


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('graph',type=Path)
    p.add_argument('mapping',type=Path)
    p.add_argument('modes',nargs='+',choices=['point','spatial'])
    args=p.parse_args()
    for result in run(args.archive,args.graph,args.mapping,args.modes):
        Path('kc_'+result['mode']+'.json').write_text(
            json.dumps(result,indent=2,allow_nan=False)+'\n')
