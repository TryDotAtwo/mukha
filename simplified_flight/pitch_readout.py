"""Decompose the first motor threshold with actual delayed input histories."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .resident_pilot import MOTOR_BODIES,FLEXOR_BODIES
from .retinal_vertical import GRAPH_ID,published
from .thermal_withdrawal import conditional,profile
from .thermal_escape_replay import A,B,C,REST,DELAY,THRESHOLD
from .vertical_archives import CLOCK,LABELS,RESPONSE,fetch,read_archive


def observations():
    with read_archive(RESPONSE) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith('/response.json')):
            meta=json.loads(archive.read(name))
            with np.load(BytesIO(archive.read(name[:-4]+'npz'))) as z:
                yield meta,z


def depolarization(impulse):
    """Point trace before the first reset, in the original update order."""
    v=REST
    g=0.
    result=np.empty(len(impulse))
    for t,x in enumerate(impulse):
        v=REST+A*(v-REST)+C*g
        result[t]=v
        g=B*g+x
    return result


def drive(a,b,unit,index,n,voltage):
    arrivals=np.zeros(n)
    positive=np.zeros(n)
    negative=np.zeros(n)
    by=defaultdict(lambda:np.zeros(n))
    for x,e,count in a.inputs(b):
        if x not in index: continue
        y=index[x]+DELAY
        times=y[y<n]
        current=count*unit[a.lookup[x]]
        if current:
            arrivals[times]+=current
            target=positive if current>0 else negative
            target[times]+=current
            by[a.kind[x] or '?'][times]+=current
    v=depolarization(arrivals)
    marked=np.flatnonzero(v>THRESHOLD)
    observed=index.get(b,[])
    if bool(len(marked))!=bool(len(observed)) or len(observed) and marked[0]!=observed[0]:
        raise ValueError(('recorded first spike',b,marked[:1],observed[:1]))
    stop=int(observed[0]) if len(observed) else n
    # The measured end-of-tick voltage equals prepare in an ungraded motor
    # cell up to the first reset. No direct current is assigned to these rows.
    if not np.array_equal(voltage[:stop],v[:stop]):
        t=int(np.flatnonzero(voltage[:stop]!=v[:stop])[0])
        raise ValueError((b,t,voltage[t],v[t]))
    t=stop if stop<n else int(np.argmax(v))
    lag=t-np.arange(t)
    kernel=C*(A**lag-B**lag)/(A-B)
    parts={k:float(seq[:t]@kernel) for k,seq in by.items() if np.any(seq[:t])}
    excit=depolarization(positive)-REST
    inhib=depolarization(negative)-REST
    # This bound relaxes the engineering rule's own pre/post requirement.
    # Even arbitrary time-varying gains in its interval cannot exceed it.
    optimistic=REST+2*excit+.5*inhib
    return dict(n_spikes=len(observed),time=t,v_mv=float(v[t]),headroom_mv=float(THRESHOLD-v[t]),
        positive_mv=float(excit[t]),negative_mv=float(inhib[t]),no_inhibition_peak_mv=float(REST+excit.max()),
        box_peak_mv=float(optimistic.max()),box_argmax=int(np.argmax(optimistic)),
        residual_mv=float(v[t]-REST-sum(parts.values())),parts_mv=parts)


def run(root,folder,out):
    fetch(CLOCK,LABELS,folder)
    a,_,_,_=published(root)
    spec,_,labels,_=conditional(folder,a,root)
    reports={}
    for meta,z in observations():
        condition=meta['condition']
        if meta['graph']!=GRAPH_ID or meta['profile']!=spec or meta['induction']:
            raise ValueError('wrong profile')
        unit=profile(spec,labels,condition.split('-',1)[1])
        n=meta['ticks']
        ids=z['monitor'].tolist()
        for trial in meta['episodes']:
            ev=z[trial+'_events']
            vm=z[trial+'_voltage']
            idx=defaultdict(list)
            for t,b in ev: idx[int(b)].append(int(t))
            index={b:np.asarray(tt,np.intp) for b,tt in idx.items()}
            rows={b:drive(a,b,unit,index,n,vm[:,ids.index(b)]) for b in MOTOR_BODIES}
            reports[condition+'_'+trial]=rows
    residual=max(abs(row['residual_mv']) for r in reports.values() for row in r.values())
    print('DECOMPOSED',len(reports),len(MOTOR_BODIES),'residual_mV',residual)
    for b in MOTOR_BODIES:
        group=[r[b] for r in reports.values()]
        quiet=[q for q in group if not q['n_spikes']]
        print('MOTOR_LIMIT',b,'flexor' if b in FLEXOR_BODIES else 'extensor',
            'events',sum(q['n_spikes'] for q in group),'trains',len(group)-len(quiet),
            'silent_peaks',*[max((q[k] for q in quiet),default=None)
                 for k in ('v_mv','no_inhibition_peak_mv','box_peak_mv')])
        if quiet:
            q=max(quiet,key=lambda q:q['v_mv'])
            print('AT_PEAK',b,q['time'],q['positive_mv'],q['negative_mv'],
                sorted(q['parts_mv'].items(),key=lambda kv:-abs(kv[1]))[:4])
    out.mkdir(exist_ok=True)
    result=dict(graph=GRAPH_ID,source=RESPONSE,first_spike_or_peak=reports,
                max_abs_decomposition_error_mv=residual,threshold_mv=THRESHOLD,
                scope='original input history, no feedback intervention or change to the network')
    (out/'readout.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
