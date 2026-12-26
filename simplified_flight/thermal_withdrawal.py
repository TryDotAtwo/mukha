"""Thermal signal and withdrawal across one isolated ambient source interval."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .signed_heat_pulse import (GRAPH_ID,published,chemistry,Routes,profile,first,
    NONREFRACTORY_ID,NONREFRACTORY_ROW,CHAIN,PPL,DT_S,AristaTonicProbe,BASE,WARM)
from .point_frontier import Pulse
from .short_pulse import ShortPulse


def conditional(folder,a,root):
    homologs=json.loads((folder/'homologs.json').read_text())
    spec,original,lock=chemistry(a,root)
    if homologs['graph']!=GRAPH_ID or homologs['source_chemistry']['sha256']!=lock['sha256']:
        raise ValueError('incompatible annotation parent')
    labels=original.copy()
    for b,nt in homologs['hypotheses'].items():
        row=a.lookup[int(b)]
        if labels[row]!='unclear' or nt not in spec['shared_assumptions']:
            raise ValueError('unexpected substitution')
        labels[row]=nt
    return spec,original,labels,lock


def run(root,folder,out):
    a,_,_,_=published(root)
    spec,original,labels,lock=conditional(folder,a,root)
    route=Routes(a)
    parent=json.loads((folder/'pulse.json').read_text())
    if (a.ids[NONREFRACTORY_ROW]!=NONREFRACTORY_ID or parent['graph']!=GRAPH_ID or
            parent['dt_s']!=DT_S or parent['unit_mv']!=spec['weight_mv_per_contact']):
        raise ValueError('wrong profile')
    legs=set().union(*parent['motor'].values())
    t0,split=parent['start'],parent['steps']
    stim=AristaTonicProbe(a.ids,allocation=parent['allocation'])
    samples=max(round(1/(rate*DT_S)) for rate in stim.target_hz(BASE))
    idx,cool=stim.project(0,BASE,t0)
    _,warm=stim.project(t0,WARM,samples)
    prefix=t0+split
    repeat=lambda y,n:np.broadcast_to(y,(n,len(idx)))
    data={}
    with np.load(folder/'pulse.npz',allow_pickle=False) as z:
        named=z['readout_body']
        read=np.array([a.lookup[int(b)] for b in named])
        if not all(np.array_equal(z[k],v) for k,v in
                [('ambient',cool),('warm',warm),('source_body',a.ids[idx])]):
            raise ValueError('source drive changed')
        # Quiet prefix is sign-independent. Compare a full active window
        # to the archived sparse implementation before using this backend.
        key=max(spec['variants'],key=lambda k:parent['results'][k]['arms']['warm']['spikes'])
        quiet=Pulse(route,profile(spec,original,key),[NONREFRACTORY_ROW])
        if quiet.window(0,idx,repeat(cool,t0),read)[0].size:
            raise ValueError('shared prefix is not quiet')
        def start(gain):
            x=ShortPulse(route,gain,[NONREFRACTORY_ROW])
            x.v[:]=quiet.v
            x.active=quiet.active
            x.tick=quiet.tick
            return x
        test=start(quiet.gain)
        ev,v,g=test.window(t0,idx,repeat(warm,split),read)
        ev[:,1]=a.ids[ev[:,1]]
        for k,y in [('events',ev),('voltage',v),('current',g)]:
            expected=z[key+'_warm_'+k]
            if y.shape!=expected.shape or y.dtype!=expected.dtype or y.tobytes()!=expected.tobytes():
                raise AssertionError((key,k,y.shape,expected.shape))
        if not len(ev):
            raise ValueError('empty backend check')
        print('PREFIX_MATCH',route.layout,key,len(ev),len(named),flush=True)
    data.update(readout_body=named,source_body=a.ids[idx],ambient=cool,warm=warm)
    report=dict(graph=GRAPH_ID,chemistry=lock,dt_s=DT_S,start=t0,split=prefix,
           end=t0+samples,allocation=stim.allocation,induction=False,point_only=True,
           warm_check=dict(label=key,spikes=len(ev)),variants=spec['variants'],
           remaining=labels.count('unclear'),results={},motor=parent['motor'])
    print('WINDOW',t0,prefix,t0+samples,'unresolved',report['remaining'],flush=True)
    def store(key,record):
        events,v,g=record
        events[:,1]=a.ids[events[:,1]]
        for n,r in [('events',events),('voltage',v),('current',g)]:
            data[key+'_'+n]=r
        return events
    unknown={int(a.ids[i]) for i,nt in enumerate(labels) if nt=='unclear'}
    for variant in spec['variants']:
        started=perf_counter()
        results={}
        for arm,drive in [('sham',cool),('warm',warm)]:
            x=start(profile(spec,labels,variant))
            name=variant+'_'+arm
            early=store(name,x.window(t0,idx,repeat(drive,split),read))
            for case,y in [('continued',drive),('withdrawn',np.zeros_like(drive))]:
                k=arm+'_'+case
                late=store(name+'_'+case,x.fork().window(prefix,idx,repeat(y,samples-split),read))
                all_events=np.vstack((early,late))
                unique,counts=np.unique(all_events[:,1],return_counts=True)
                by_body=dict(zip(map(int,unique),map(int,counts)))
                totals=lambda bodies:{int(b):by_body.get(int(b),0) for b in bodies}
                teachers=totals(PPL)
                motors=totals(sorted(legs))
                path=totals(CHAIN)
                last=int(all_events[-1,0]) if len(all_events) else None
                active_types=Counter(str(a.kind[int(b)]) for b in unique)
                firsts={int(b):first(all_events,b) for b in named}
                results[k]=dict(total=len(all_events),first_window=len(early),tail=len(late),
                       last=last,cells=len(unique),per_source=totals(a.ids[idx]),chain=path,
                       teachers=teachers,motors=motors,firsts=firsts,
                       unresolved=sorted(unknown&set(by_body)),types=active_types)
                print('HEAT',variant,k,'early',len(early),'late',len(late),'cells',len(unique),
                      'last',last,'ambiguous',len(results[k]['unresolved']),
                      'chain',list(path.values()),'PPL',teachers,'motors',
                      {b:n for b,n in motors.items() if n},flush=True)
        report['results'][variant]=results
        print('SECONDS',variant,perf_counter()-started,flush=True)
    out.mkdir(exist_ok=True)
    (out/'withdrawal.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'withdrawal.npz',**data)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
