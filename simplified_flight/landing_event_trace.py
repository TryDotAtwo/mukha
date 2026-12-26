"""Read the landing pathway in the pinned graph and existing warm/sham events."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow.feather import read_table

from .retinal_vertical import GRAPH_ID,published
from .thermal_withdrawal import conditional,profile
from .thermal_event_clock import events,at
from .thermal_escape_replay import DELAY,A,B,C,REST,RESET,REFRACTORY,THRESHOLD
from .resident_pilot import MOTOR_BODIES

DN=('DNp07','DNp10','DNp47','DNg79','DNb05')
VISUAL=('LPLC4','LPLC3','LLPC2','LLPC3')
INTER=('PS058','IN12A001','IN13A006')
TYPES=VISUAL+DN+INTER


def onset(a,gain,target,index,end):
    y=np.zeros(end)
    arrivals={}
    for x,e,n in a.inputs(target):
        if x not in index:
            continue
        k=a.kind[x] or '?'
        z=arrivals.setdefault(k,np.zeros(end))
        y[index[x]]+=n*gain[a.lookup[x]]
        z[index[x]]+=n*gain[a.lookup[x]]
    v,g=REST,0.
    best=REST
    when=0
    for t in range(end):
        v=REST+A*(v-REST)+C*g
        if v>best:
            best=v
            when=t
        if v>THRESHOLD:
            break
        g=B*g+y[t]
    lag=when-np.arange(when)
    weight=C*(A**lag-B**lag)/(A-B)
    parts={k:float(z[:when]@weight) for k,z in arrivals.items()}
    return dict(at=when,spike=bool(best>THRESHOLD),value_mv=float(best),
                contributions_mv=parts,residual_mv=float(best-REST-sum(parts.values())))


def run(root,folder,out):
    a,_,paths,_=published(root)
    spec,_,labels,lock=conditional(folder,a,root)
    d=json.loads((folder/'withdrawal.json').read_text())
    if d['graph']!=GRAPH_ID or d['chemistry']!=lock:
        raise ValueError('unmatched histories')
    names=read_table(root/'nodes.feather',columns=['bodyId','flywireType'])
    aliases=dict(zip(names['bodyId'].to_pylist(),names['flywireType'].to_pylist(),strict=True))
    cells={k:sorted(b for b,v in a.kind.items() if v==k) for k in TYPES}
    alt={k:dict(Counter(a.kind[b] or '?' for b,v in aliases.items() if v==k)) for k in TYPES}
    print('LANDING_TYPES',{k:len(g) for k,g in cells.items()},alt,flush=True)
    sets={'retina':set(a.receptors),'lamina':{y for k in ('l1','l2','retina_to_l3') for x,y,n in paths[k]},
          'medulla':{y for x,y,n in paths['lamina_to_tm']},'T5':{y for x,y,n in paths['tm_to_t5']},
          'VS':{b for b,k in a.kind.items() if k=='VS'}}
    # Report all direct inputs irrespective of annotation or sign. Keep full
    # body/edge identity for the orders of interest, including silent cells.
    monitor={b for group in cells.values() for b in group}|set(MOTOR_BODIES)
    mapping={b:dict(kind=a.kind[b],side=a.side[b],instance=a.instance[b],nt=labels[a.lookup[b]])
             for b in sorted(monitor)}
    counts={}
    pairs=[]
    upstream={}
    for y in sorted(monitor):
        target=a.kind[y] if y not in MOTOR_BODIES else str(y)
        for x,e,n in a.inputs(y):
            source=a.kind[x] or '?'
            visual=next((k for k,g in sets.items() if x in g),None)
            by_source=counts.setdefault(target,{}).setdefault(source,[0,0,0])
            by_source[0]+=1
            by_source[1]+=n
            if visual is not None:
                by_source[2]+=n
            if x in monitor or visual is not None:
                pairs.append((x,y,int(e),n,visual))
            if target in VISUAL:
                upstream.setdefault(x,set()).add(target)
    for target in TYPES:
        classes=counts.get(target,{})
        major=sorted(classes.items(),key=lambda x:-x[1][1])
        print('LANDING_CONTACTS',target,'top',major[:6],
              'panel',{k:v for k,v in major if v[2] or k in TYPES},flush=True)
    second={}
    for middle,targets in upstream.items():
        for x,e,n in a.inputs(middle):
            origin=next((k for k,g in sets.items() if x in g),None)
            if origin:
                for target in targets:
                    k=a.kind[middle] or '?'
                    by=second.setdefault(target,{}).setdefault(origin,{}).setdefault(k,[0,0])
                    by[0]+=1
                    by[1]+=n
    for target,c in second.items():
        print('LANDING_SECOND',target,{k:sorted(v.items(),key=lambda x:-x[1][1])[:4] for k,v in c.items()},flush=True)
    detail={}
    with np.load(folder/'withdrawal.npz') as f:
        for variant in d['variants']:
            for arm in ('sham','warm'):
                record=events(f,variant,arm)
                index={}
                for t,b in record:
                    if t+DELAY<d['end']:
                        index.setdefault(int(b),[]).append(int(t)+DELAY)
                times={b:at(record,b) for b in sorted(monitor)}
                active={k:[len([b for b in g if times[b]]),sum(len(times[b]) for b in g),
                           min((times[b][0] for b in g if times[b]),default=None)]
                        for k,g in cells.items()}
                gain=profile(spec,labels,variant)
                print('LANDING_ACTIVE',variant,arm,active,flush=True)
                recon={}
                for b in sorted({b for k in DN+INTER for b in cells[k]}|set(MOTOR_BODIES)):
                    q=onset(a,gain,b,index,d['end'])
                    if q['spike']!=bool(times[b]) or (q['spike'] and q['at']!=times[b][0]):
                        raise ValueError(('first event mismatch',variant,arm,b))
                    recon[b]=q
                    if a.kind[b]=='DNb05' or b in MOTOR_BODIES and times[b]:
                        top=sorted(q['contributions_mv'].items(),key=lambda x:-x[1])[:5]
                        print('LANDING_SOURCE',variant,arm,b,a.kind[b],q['at'],q['spike'],top,
                              'visual',{k:round(x,5) for k,x in q['contributions_mv'].items() if k in VISUAL},flush=True)
                detail[variant+'_'+arm]=dict(events=times,by_type=active,first_or_peak=recon)
    out.mkdir(exist_ok=True)
    result=dict(graph=GRAPH_ID,cells=mapping,crosswalk=alt,incoming=counts,pairs=pairs,
                types_in_two_steps=second,conditions=detail)
    (out/'landing_trace.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
