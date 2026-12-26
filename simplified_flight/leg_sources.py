"""Anatomical routes and a recorded input budget for silent right-leg motor pools."""
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow.feather import read_table

from .refire_access import motor_roster
from .retinal_vertical import GRAPH_ID,published
from .thermal_escape_replay import A,B,C,REST,DELAY,THRESHOLD
from .thermal_withdrawal import conditional,profile
from .vertical_archives import CLOCK,LABELS,RESPONSE,fetch,read_archive
from .pitch_readout import depolarization


SIGNS=('https://github.com/TryDotAtwo/mukha/releases/download/pitch-chemistry-20261226/pitch-chemistry.zip',
       '974ba223e7723fcfa2acddbd63d1337292debf8de3f93114e7af2130850eb159')


def annotation(root):
    columns=['bodyId','class','subclass','rootSide','entryNerve','type','instance']
    return {r['bodyId']:r for r in read_table(root/'nodes.feather',columns=columns).to_pylist()
            if r['entryNerve']=='ProLN'}


def motor_table(roster):
    match={}
    wanted=set().union(*roster.values())
    with Path('reports/malecns_manc_motor_targets.csv').open(newline='') as src:
        for r in csv.DictReader(src):
            b=int(r['bodyId'])
            if b in wanted:
                match[b]={k:r[k] for k in ('bodyId','source_type_label','manc_bodyid','manc_target',
                                        'manc_systematic_type','source_label_disagreement','status')}
    if set(match)!=wanted: raise ValueError('motor crosswalk')
    return match


def wiring(a,roster,spec,labels,root):
    rows=annotation(root)
    right={b for b,r in rows.items() if r['rootSide']=='R'}
    groups=defaultdict(set)
    for b in right:
        cl=rows[b]['class'] or 'no_class'
        sc=rows[b]['subclass'] or '?'
        groups[cl].add(b)
        if cl=='mechanosensory_proprioceptive':
            groups[sc].add(b)
    print('ENTRY',len(right),{k:len(g) for k,g in groups.items()},flush=True)
    lut=spec['shared_assumptions']
    # Source counts from the sensory annotation only. No target-dependent binding.
    targets=sorted(set().union(*roster.values()))
    presyn=set(x for y in targets for x,e,n in a.inputs(y))
    links={y:[(x,e,n) for x,e,n in a.inputs(y) if x in right] for y in presyn|set(targets)}
    direct={}
    indirect={}
    all_paths={}
    for y in targets:
        direct[y]=links[y]
        indirect[y]=[(x,e1,n1,z,e2,n2) for z,e2,n2 in a.inputs(y) if z not in (y,)
                     for x,e1,n1 in links[z] if x not in (z,y)]
    for name,pool in roster.items():
        print('POOL',name,len(pool),flush=True)
        for group,left in sorted(groups.items()):
            direct_rows=[(x,y,n) for y in pool for x,e,n in direct[y] if x in left]
            relays=defaultdict(set)
            for y in pool:
                for x,e1,n1,z,e2,n2 in indirect[y]:
                    if x not in left: continue
                    k1=lut.get(labels[a.lookup[x]])
                    k2=lut.get(labels[a.lookup[z]])
                    key='unresolved' if k1 is None or k2 is None else (
                        'E_to_E' if k1>0 and k2>0 else 'E_to_I' if k1>0 and k2<0 else 'other')
                    relays[key].add(z)
            key=name+'/'+group
            all_paths[key]=dict(n=len(left),direct=direct_rows,
                relay_types={kind:dict(Counter(a.kind[b] or '?' for b in cells))
                             for kind,cells in relays.items()})
            if direct_rows or group in ('chordotonal organ','unknown_sensory'):
                print('GROUP',key,len(direct_rows),sum(w for x,y,w in direct_rows),
                      {k:len(z) for k,z in relays.items()},flush=True)
    names=('SNpp50','SNpp51','SNpp39','SNpp41')
    named={}
    for k in names:
        q={b for b in right if a.kind[b]==k}
        named[k]={}
        for label,pool in roster.items():
            ds=[(x,y,n) for y in pool for x,e,n in direct[y] if x in q]
            paths={(x,z,y) for y in pool for x,e1,n1,z,e2,n2 in indirect[y] if x in q}
            ztypes=Counter(a.kind[z] or '?' for x,z,y in paths)
            named[k][label]=dict(sources=sorted(q),direct=ds,via=dict(ztypes))
            print('MOTIF',k,label,len(q),sum(n for x,y,n in ds),len(paths),
                  {i:ztypes[i] for i in ('IN19A005','IN19A015','IN21A004')},flush=True)
    # Which cells actually supply the largest pools of cholinergic contacts?
    upstream={}
    for group,pool in roster.items():
        by=defaultdict(lambda:Counter())
        for y in pool:
            for x,e,n in a.inputs(y):
                by[labels[a.lookup[x]]][a.kind[x] or '?']+=n
        upstream[group]={k:dict(g.most_common()) for k,g in by.items()}
        print('ACH_ANATOMY',group,sum(by['acetylcholine'].values()),
              by['acetylcholine'].most_common(6),flush=True)
    related={x for y,paths in indirect.items() for x,e1,n1,z,e2,n2 in paths}
    related|={z for y,paths in indirect.items() for x,e1,n1,z,e2,n2 in paths}
    related|=right
    return dict(roster=roster,motor_match=motor_table(roster),source_rows={b:rows[b] for b in right},
        source_chemistry={b:[a.kind[b],labels[a.lookup[b]]] for b in related},direct=direct,
        indirect=indirect,groups=all_paths,named=named,contacts=upstream)


def all_histories(spec,labels):
    for source in (RESPONSE,SIGNS):
        with read_archive(source) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/response.json')):
                meta=json.loads(z.read(name))
                if meta['profile']!=spec or meta['graph']!=GRAPH_ID or meta['induction']:
                    raise ValueError('unmatched event history')
                key=meta['condition']
                with np.load(BytesIO(z.read(name[:-4]+'npz'))) as series:
                    gain=(series['effective_point_mv_per_contact'] if source==SIGNS
                          else profile(spec,labels,key.split('-',1)[1]))
                    for trial in meta['episodes']:
                        yield key+'_'+trial,meta['ticks'],series[trial+'_events'],gain


def tone(a,roster,spec,labels,root):
    targets=roster['accessory']+roster['main']
    viewed={x for b in targets for x,e,n in a.inputs(b)}|set(targets)
    data={}
    for key,n,events,gain in all_histories(spec,labels):
        times=defaultdict(list)
        for t,b in events:
            if int(b) in viewed: times[int(b)].append(int(t))
        idx={b:np.array(tt,np.intp) for b,tt in times.items()}
        rows={}
        for b in targets:
            if b in times: raise ValueError(('unexpected flexion spike',key,b))
            totals=Counter()
            tr=np.zeros(n)
            ach=np.zeros(n)
            plus=np.zeros(n)
            unknown=np.zeros(n)
            for x,e,m in a.inputs(b):
                if x not in idx: continue
                t=idx[x]+DELAY
                t=t[t<n]
                i=a.lookup[x]
                w=m*gain[i]
                tr[t]+=w
                if w>0:
                    plus[t]+=w
                    totals[a.kind[x] or '?']+=len(t)*m
                if labels[i]=='acetylcholine': ach[t]+=m*spec['weight_mv_per_contact']
                if labels[i]=='unclear': unknown[t]+=m*spec['weight_mv_per_contact']
            v=depolarization(tr)
            exc=depolarization(plus)
            va=depolarization(ach)
            free=depolarization(ach+unknown)
            if np.any(v>THRESHOLD):
                raise ValueError(('wrong reconstruction',key,b,float(v.max())))
            rows[b]=dict(peak_mv=float(v.max()),positive_mv=float(exc.max()),
                         ach_peak_mv=float(va.max()),all_unclear_positive_mv=float(free.max()),
                         positive_deliveries=dict(totals))
        data[key]=rows
    for b in targets:
        r=[row[b] for row in data.values()]
        best=max(r,key=lambda x:x['positive_mv'])
        peaks=[max(x[k] for x in r) for k in ('peak_mv','positive_mv','ach_peak_mv','all_unclear_positive_mv')]
        print('TONE',b,a.kind[b],*[round(x,5) for x in peaks],
              Counter(best['positive_deliveries']).most_common(4),flush=True)
    print('RECORDED',len(data),len(targets),flush=True)
    return dict(roster=roster,threshold=THRESHOLD,histories=data,sources=[RESPONSE,SIGNS])


def run(task):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        a,_,_,_=published(root)
        roster=motor_roster(a,'R')
        fetch(CLOCK,LABELS,root)
        spec,_,labels,_=conditional(root,a,root)
        result={'wiring':wiring,'tone':tone}[task](a,roster,spec,labels,root)
        folder=Path('vertical')
        folder.mkdir(exist_ok=True)
        result['graph']=GRAPH_ID
        (folder/(task+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
