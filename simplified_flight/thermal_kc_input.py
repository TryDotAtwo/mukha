"""Direct KC dependence of PPL activity in a signed fast-current experiment."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .thermal_withdrawal import conditional,GRAPH_ID,PPL,profile,published
from .thermal_event_clock import events,at
from .thermal_escape_replay import DELAY,A,B,C,REST,RESET,REFRACTORY,THRESHOLD


def pool(kind):
    if (kind or '').startswith('KCg'):
        return 'gamma'
    return 'other_KC' if (kind or '').startswith('KC') else 'non_KC'


def train(arrivals):
    v,g,ready=REST,0.,0
    fired=[]
    peak=REST
    for t,u in enumerate(arrivals):
        if t>=ready:
            v=REST+A*(v-REST)+C*g
            peak=max(peak,v)
            if v>THRESHOLD:
                fired.append(t)
                v,g,ready=RESET,0.,t+REFRACTORY
            else:
                g=B*g+u
    return fired,peak


def run(root,folder,out):
    d=json.loads((folder/'withdrawal.json').read_text())
    a,_,_,_=published(root)
    spec,_,labels,lock=conditional(folder,a,root)
    if d['graph']!=GRAPH_ID or d['chemistry']!=lock or d['induction'] or not d['point_only']:
        raise ValueError('incompatible thermal data')
    end=d['end']
    results={}
    groups={}
    for b in PPL:
        inputs=a.inputs(b)
        groups[b]={k:dict(types=dict(Counter(a.kind[x] or '?' for x,_,_ in inputs
                                  if pool(a.kind[x])==k and k!='non_KC')),
                          contacts=sum(n for x,_,n in inputs if pool(a.kind[x])==k),
                          pairs=sum(pool(a.kind[x])==k for x,_,n in inputs))
                   for k in ('gamma','other_KC','non_KC')}
        print('KC_TYPES',b,groups[b],flush=True)
    plans={'intact':(), 'no_gamma':('gamma',),'no_other':('other_KC',),
           'no_KC':('gamma','other_KC')}
    with np.load(folder/'withdrawal.npz') as f:
        for v in d['variants']:
            gain=profile(spec,labels,v)
            if any(gain[a.lookup[b]] for b in PPL):
                raise ValueError('PPL is not a sink in this fast-current model')
            results[v]={}
            for arm in ('sham','warm'):
                seq=events(f,v,arm)
                rows={}
                for t,b in seq:
                    if t+DELAY<end:
                        rows.setdefault(int(b),[]).append(int(t)+DELAY)
                result={}
                for b in PPL:
                    currents={k:np.zeros(end) for k in plans}
                    active=Counter()
                    for x,e,n in a.inputs(b):
                        if x not in rows:
                            continue
                        presyn=pool(a.kind[x])
                        active[presyn]+=len(rows[x])
                        for key,mask in plans.items():
                            if presyn not in mask:
                                currents[key][rows[x]]+=gain[a.lookup[x]]*n
                    summary={}
                    for key,wave in currents.items():
                        fired,peak=train(wave)
                        summary[key]=dict(spikes=fired,peak_mv=peak)
                    if summary['intact']['spikes']!=at(seq,b):
                        raise ArithmeticError((v,arm,b,'baseline mismatch'))
                    result[b]=dict(arms=summary,arriving=active)
                    print('KC_TEST',v,arm,b,active,
                          {k:[len(s['spikes']),round(s['peak_mv'],4)] for k,s in summary.items()},flush=True)
                results[v][arm]=result
    out.mkdir(exist_ok=True)
    data=dict(graph=GRAPH_ID,groups=groups,results=results,
        scope='specific direct edge interventions valid only in the absence of fast PPL output and learning')
    (out/'kc_input.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
