"""Read only previously recorded neural events. No second network simulation."""
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .thermal_withdrawal import conditional,GRAPH_ID,PPL,profile,published
from .signed_heat_pulse import VP2
from .thermal_escape_replay import DELAY,A,B,C,REST,RESET,REFRACTORY,THRESHOLD


def events(f,key,arm,tail='continued'):
    stem=key+'_'+arm
    return np.vstack((f[stem+'_events'],f[stem+'_'+tail+'_events']))


def at(seq,b):
    return seq[seq[:,1]==b,0].tolist()


def align(warm,sham,stop,anchor,observed):
    # Sign-independent anchor rule. No shifting to maximize similarity.
    anchors=[min(t for t,b in seq if b in anchor) for seq in (warm,sham)]
    length=int(stop-max(anchors))
    a,b=[{(int(t-s),int(i)) for t,i in seq if s<=t<s+length}
         for seq,s in zip((warm,sham),anchors,strict=True)]
    def effect(i):
        return [sum(j==i for t,j in arm) for arm in (a,b)]
    difference=a^b
    d=min((t for t,j in difference),default=None)
    return dict(anchor=list(map(int,anchors)),width=length,common=len(a&b),total=[len(a),len(b)],
                first_difference=d,at_difference=sorted(j for t,j in difference if t==d),
                counts={i:effect(i) for i in observed})


def explain(a,target,seq,begin,end,gain,labels):
    # Rebuild the target only. Parent is silent and has no pending spikes.
    # The teacher and motor cells have no externally imposed drive.
    i=a.lookup[target]
    edges={x:(int(e),int(w)) for x,e,w in a.inputs(target)}
    arrivals=[[] for _ in range(end)]
    for t,b in seq:
        if b in edges and t+DELAY<end:
            e,w=edges[b]
            arrivals[t+DELAY].append((int(b),e,w,float(w*gain[a.lookup[b]])))
    fired=[]
    v=REST
    g=0.
    ready=begin
    first=None
    peak=None
    for tick in range(begin,end):
        if tick<ready:
            continue
        v=REST+A*(v-REST)+C*g
        if peak is None or v>peak[0]:
            peak=(v,tick,ready)
        if v>THRESHOLD:
            if first is None:
                first=(v,tick,ready)
            fired.append(tick)
            v,g=RESET,0.
            ready=tick+REFRACTORY
        else:
            g=B*g+sum((u[3] for u in arrivals[tick]),0.)
    if fired!=at(seq,target):
        raise ArithmeticError((target,'target reconstitution',fired,at(seq,target)))
    value,t,age=first or peak
    contributions=Counter()
    for k in range(age,t):
        kernel=C*(A**(t-k)-B**(t-k))/(A-B)
        for b,e,w,weight in arrivals[k]:
            contributions[b]+=weight*kernel
    inputs=[dict(body=b,type=a.kind[b],edge=edges[b][0],contacts=edges[b][1],
                 signed_mv=x,label=labels[a.lookup[b]]) for b,x in contributions.most_common()]
    return dict(fired=fired,first_or_peak=t,prepare_mv=value,
                reconstruction_residual_mv=value-REST-math.fsum(contributions.values()),inputs=inputs)


def run(root,folder,out):
    data=json.loads((folder/'withdrawal.json').read_text())
    a,_,_,_=published(root)
    spec,_,labels,lock=conditional(folder,a,root)
    if data['graph']!=GRAPH_ID or data['chemistry']!=lock or not data['point_only'] or data['induction']:
        raise ValueError('incompatible event history')
    start,end=data['start'],data['end']
    panel=sorted(set(PPL)|{int(i) for arm in data['results'].values() for row in arm.values()
                               for i,n in row['motors'].items() if n})
    results={}
    with np.load(folder/'withdrawal.npz') as f:
        for variant in data['variants']:
            gain=profile(spec,labels,variant)
            r={}
            for arm in ('warm','sham'):
                rows=events(f,variant,arm)
                aff={b:at(rows,b) for _,b,_ in VP2}
                r[arm]=dict(afferents=aff,targets={})
                print('AFFERENTS',variant,arm,aff,flush=True)
                for b in panel:
                    detail=explain(a,b,rows,start,end,gain,labels)
                    r[arm]['targets'][b]=detail
                    direct=detail['inputs']
                    print('DRIVERS',variant,arm,b,detail['fired'],'t',detail['first_or_peak'],
                          'v',round(detail['prepare_mv'],5),
                          'positive',[(x['body'],x['type'],round(x['signed_mv'],4)) for x in direct[:3]],
                          'negative',[(x['body'],x['type'],round(x['signed_mv'],4)) for x in direct[-2:]],
                          'residual',detail['reconstruction_residual_mv'],flush=True)
            r['aligned']={}
            for side in ('R','L'):
                anchors={b for _,b,s in VP2 if s==side}
                matched=align(events(f,variant,'warm'),events(f,variant,'sham'),end,anchors,panel)
                r['aligned'][side]=matched
                print('ALIGN',variant,side,matched,flush=True)
            results[variant]=r
    out.mkdir(exist_ok=True)
    (out/'aligned.json').write_text(json.dumps(dict(graph=GRAPH_ID,results=results),
                                               allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
