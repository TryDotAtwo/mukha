"""First threshold ambiguity by chemistry on saved spike trains. No graph replay."""
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from pyarrow.feather import read_table

from .retinal_vertical import GRAPH_ID, published
from .thermal_access import NONREFRACTORY_ID
from .thermal_escape_replay import REST, THRESHOLD, REFRACTORY, A, B, C, DELAY
from .signed_heat_pulse import profile, VP2
from .point_frontier import chemistry


def observed(a,root,lock):
    with ZipFile(root/'graph.zip') as z:
        if lock['source'] not in z.namelist():
            raise ValueError('individual labels need the same archived chemistry')
        tab=read_table(BytesIO(z.read(lock['source'])),
            columns=['body','predicted_nt','predicted_nt_confidence','ground_truth'])
        meta={b:(p,z,g) for b,p,z,g in zip(*(col.to_pylist() for col in tab.columns),strict=True)}
    tab=read_table(root/'nodes.feather',columns=['bodyId','superclass','class','status'])
    names={b:(su,cl,st) for b,su,cl,st in zip(*(col.to_pylist() for col in tab.columns),strict=True)}
    def details(b):
        p,x,g=meta.get(b,(None,None,None))
        return dict(body=b,kind=a.kind[b],instance=a.instance[b],fields=names[b],individual=p,
                    confidence=x if x is not None and math.isfinite(x) else None,ground_truth=g)
    return details


def explain(a,seq,target,end,labels,gains,kick,describe):
    # All emitted histories preceding end are identical. Reset removes
    # all earlier input, arrivals during dead time and on a spike are lost.
    prior=[t for t,b in seq if b==target]
    start=0 if not prior else max(prior)+(1 if target==NONREFRACTORY_ID else REFRACTORY)
    if start>end:
        raise ValueError('refractory disagreement')
    i=a.lookup[target]
    lo,hi=a.ptr[i:i+2]
    pairs={int(a.ids[a.src[e]]):(int(a.src[e]),int(a.weights[e]),e)
           for e in range(int(lo),int(hi))}
    relevant=sorted((t,b,*pairs[b]) for t,b in seq if b in pairs and start<=t+DELAY<end)
    lo_v=math.fsum(kick[t]*A**(end-t) for t in range(start,end)) if kick is not None else 0.
    certain=[]
    uncertain=[]
    influence=Counter()
    for t,b,j,n,e in relevant:
        k=end-t-DELAY
        h=C*(A**k-B**k)/(A-B)
        change=h*n*gains[0][j]
        if labels[j]=='unclear':
            influence[b]+=float(change)
            uncertain.append([t,b,e,n,float(change)])
        else:
            certain.append(float(change))
    base=REST+lo_v+math.fsum(certain)
    r=math.fsum(influence.values())
    return dict(target=describe(target),ready_from=start,first_tick=end,external_mv=lo_v,
                clear_mv=math.fsum(certain),unclear_mv=r,threshold_mv=THRESHOLD,
                approximate_prepare_mv=[base+r,base-r],ambiguous_events=uncertain,
                sources=[dict(**describe(b),contribution_mv=v) for b,v in influence.most_common()])


def run(root,folder,out):
    a,_,_,_=published(root)
    spec,labels,lock=chemistry(a,root)
    description=observed(a,root,lock)
    record=json.loads((folder/'pulse.json').read_text())
    if record['graph']!=GRAPH_ID or record['chemistry']!=lock:
        raise ValueError('pulse identity')
    plus,minus=sorted(record['results'],key=lambda x:-record['variants'][x])
    gains=[profile(spec,labels,v) for v in (plus,minus)]
    if not all((x==y or x==-y and k=='unclear') for x,y,k in zip(*gains,labels,strict=True)):
        raise ValueError('the comparison needs opposite signs on unclear cells')
    begin=record['start']
    result=dict(graph=GRAPH_ID,unit_mv=record['unit_mv'],conditions={})
    with np.load(folder/'pulse.npz',allow_pickle=False) as f:
        aff={int(b):i for i,b in enumerate(f['source_body'])}
        half={b:s for _,b,s in VP2}
        cool,hot=f['ambient'],f['warm']
        for arm in record['results'][plus]['arms']:
            events=[{tuple(map(int,u)) for u in f[v+'_'+arm+'_events']} for v in (plus,minus)]
            diff=events[0]^events[1]
            if not diff:
                result['conditions'][arm]=dict(identical=True)
                continue
            end=min(t for t,b in diff)
            seq=sorted((t,b) for t,b in events[0] if t<end)
            changed=sorted(b for t,b in diff if t==end)
            causes=[]
            for b in changed:
                kick=None
                if b in aff:
                    cell=aff[b]
                    on=arm=='warm' or (arm=='left' and half[b]=='L') or (arm=='right' and half[b]=='R')
                    kick=np.full(end,cool[cell])
                    if on:
                        kick[begin:]=hot[cell]
                proof=explain(a,seq,b,end,labels,gains,kick,description)
                voltage=proof['approximate_prepare_mv']
                if [v>THRESHOLD for v in voltage]!=[(end,b) in e for e in events]:
                    raise ArithmeticError('first spike not explained by the differing current')
                causes.append(proof)
            active=[set(b for t,b in e) for e in events]
            common=active[0]&active[1]
            ambiguity={b for active_set in active for b in active_set if labels[a.lookup[b]]=='unclear'}
            branches=[dict(ambiguous=sum(labels[a.lookup[b]]=='unclear' for t,b in e),
                           classes=dict(Counter(str(description(b)['fields'][0]) for t,b in e)))
                      for e in events]
            result['conditions'][arm]=dict(first_tick=end,latency_ticks=end-begin,
                identical_events_before=len(seq),common_cells=len(common),common_events=len(events[0]&events[1]),
                causes=causes,branches=branches,ambiguous_firings=[description(b) for b in sorted(ambiguity)])
            print('CHEM_FIRST',arm,end,len(seq),len(common),
                json.dumps([(p['target']['body'],p['target']['kind'],p['approximate_prepare_mv'],
                [(u['body'],u['kind'],u['fields'],u['individual'],u['ground_truth'],u['contribution_mv'])
                 for u in p['sources']]) for p in causes]),flush=True)
            print('CHEM_CLASSES',arm,json.dumps(branches),flush=True)
    out.mkdir(exist_ok=True)
    (out/'first.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
