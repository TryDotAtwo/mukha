"""Distinct tests of a readout perturbation and an upstream monoamine input."""
from collections import Counter,defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from .pitch_synaptic_memory import _DT_S,_MEMORY_DECAY
from .learning_gate import DELAY_NS,GRAPH_SHA256
from .thermal_escape_replay import A,B,C,REST,RESET,THRESHOLD,REFRACTORY
from .terminal_events import published,AMINES,EXCHANGE,read_archive
from .point_frontier import chemistry


def effect(row,y):
    # Only histories from rest allow exact first-difference localization.
    if row['start']!=0:raise ValueError('truncated physical history')
    n=row['stop']
    expected=row['events'].get(str(y),[])
    aff=[r for _,r in sorted(row['inputs'].items(),key=lambda p:int(p[0])) if r[1]==y and r[3] and r[6]]
    inputs=np.zeros((n,len(aff)))
    total=np.zeros(n)
    for k,(x,_,m,w,_,_,arrivals,_) in enumerate(aff):
        inputs[arrivals,k]=w*m
        total[arrivals]+=w*m
    # Fixed historical clip of [-.5,+1] at end of training. No claim that
    # either endpoint is actually reachable from a physical teacher.
    retain=_MEMORY_DECAY**round(DELAY_NS*1e-9/_DT_S)
    lower,upper=-.5*retain,retain
    v,g=REST,0.
    dv,dg=np.zeros(len(aff)),np.zeros(len(aff))
    ready=0
    emitted=[]
    crossings={}
    for t,inbox in enumerate(total):
        if t<ready:continue
        v=REST+A*(v-REST)+C*g
        dv=A*dv+C*dg
        low,high=dv*lower,dv*upper
        crossed=v>THRESHOLD
        possible=(v+np.minimum(low,high)<=THRESHOLD if crossed else v+np.maximum(low,high)>THRESHOLD)
        for j in np.flatnonzero(possible):
            x=aff[j][0]
            if x not in crossings:
                crossings[x]=[t,'lost' if crossed else 'added',float(v),float(dv[j])]
        if crossed:
            emitted.append(t)
            v,g=RESET,0.
            dv.fill(0.)
            dg.fill(0.)
            ready=t+REFRACTORY
        else:
            g=B*g+inbox
            dg=B*dg+inputs[t]*_MEMORY_DECAY**t
    if expected!=emitted:raise ArithmeticError(('input replay',y,expected,emitted))
    return crossings


def transfer(hist,summary):
    readout={}
    for y,info in summary.items():
        if not info['emitting']:continue
        target=int(y)
        out={k:effect(row,target) for k,row in hist.items() if row['start']==0}
        possible=set().union(*(set(x) for x in out.values()))
        writes=set(map(int,info['prepost_with_transmission']))
        # A different first presynaptic train has to arrive before the
        # first changed postsynaptic decision, since until then resets match.
        sight=Counter()
        tilt=Counter()
        def changed(left,right):
            a,b=hist[left],hist[right]
            delta=set(a['events'].get(y,[]))^set(b['events'].get(y,[]))
            end=min(delta) if delta else min(a['stop'],b['stop'])
            def delivered(row):
                return {r[0]:set(t for t in r[6] if t<end) for r in row['inputs'].values() if r[1]==target and r[3]}
            l,r=delivered(a),delivered(b)
            return {j for j in set(l)|set(r) if l.get(j,set())!=r.get(j,set())}
        for key in out:
            condition,trial=key.rsplit('_',1)
            if trial=='blind':
                angles=[x for x in out if x.rsplit('_',1)[0]==condition and x!=key]
                if len(angles)!=2:raise ValueError('expected two angles')
                for angle in angles:sight.update(changed(angle,key))
                tilt.update(changed(*angles))
        print('TRANSFER',y,len(out),'prepost',len(writes),'can_flip',len(possible),
              'both',len(writes&possible),'sight',len(writes&possible&sight.keys()),
              'direction',len(writes&possible&tilt.keys()))
        readout[y]=dict(crossings=out,sight=sight,tilt=tilt)
    return readout


def amines(hist,summary):
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,_,_=published(root)
    spec,labels,_=chemistry(a,root)
    # Test all presynaptic cells with a recorded opportunity, before looking
    # at the response to conditioning. No center-to-periphery projection added.
    writes={int(y):set(map(int,j['prepost_with_transmission'])) for y,j in summary.items() if j['emitting']}
    pre=set().union(*writes.values())
    links={x:[(int(b),int(e),int(n),labels[a.lookup[b]]) for b,e,n in a.inputs(x)
              if labels[a.lookup[b]] in AMINES] for x in pre}
    sources={b for r in links.values() for b,_,_,_ in r}
    print('AMINE_SOURCES',len(sources),Counter(labels[a.lookup[b]] for b in sources))
    trials={}
    with read_archive(EXCHANGE) as z:
        for name in sorted(k for k in z.namelist() if k.endswith('/exchange.json')):
            parent=json.loads(z.read(name))
            key=name.split('/')[0]
            trials[key]={}
            with np.load(BytesIO(z.read(name[:-4]+'npz'))) as q:
                for arm in ('contingent','yoked'):
                    events=q[arm+'_events']
                    sub=events[np.isin(events[:,1],list(sources))]
                    trains=defaultdict(list)
                    for t,b in sub:trains[int(b)].append(int(t))
                    trials[key][arm]=dict(trains)
            for y,inputs in writes.items():
                total=set()
                active=set()
                changed=set()
                after=set()
                for x in inputs:
                    for b,e,n,s in links[x]:
                        total.add(x)
                        u,v=(trials[key][arm].get(b,[]) for arm in ('contingent','yoked'))
                        if u or v:active.add(x)
                        diff=set(u)^set(v)
                        if not diff:continue
                        changed.add(x)
                        for arm in ('contingent','yoked'):
                            row=hist[key+'_'+arm]
                            a0=row['events'].get(str(x),[])
                            a1=row['events'].get(str(y),[])
                            # Emission order only. No assumption of a local
                            # dopamine dose or delay, or of a shared compartment.
                            if a0 and any(a0[0]<t<max(diff) for t in a1):after.add(x)
                trials[key][str(y)]=dict(linked=sorted(total),active=sorted(active),
                                         changed=sorted(changed),after=sorted(after))
                print('AMINE',parent['tilt'],y,len(inputs),len(total),len(active),len(changed),len(after))
    return dict(links=links,annotations={b:[a.kind[b],labels[a.lookup[b]]] for b in sources},trials=trials)


if __name__=='__main__':
    report=json.loads(Path('parent/terminals.json').read_text())
    if report['graph']!=GRAPH_SHA256:raise ValueError('different anatomy')
    kind=sys.argv[1]
    result={'transfer':transfer,'amines':amines}[kind](report['rows'],report['summary'])
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/(kind+'.json')).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
