"""Equal contact exposure at different lags on the diagnostic VP2 boundary."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from .antenna_ambient import anatomy,bind,records,LocalFeedback,advance
from .flight_reinforcement import AristaTonicProbe
from .thermal_escape_replay import REST,DELAY,GRAPH,DT_MS,B


def response(a,ordered,source_ticks,end,mode,assembly=None):
    src=a.groups['TRN_VP2']
    # VP2 point emission times are now boundary data. The other rows
    # evolve normally, including APL when its input is nonzero.
    cells=np.setdiff1d(a.cells,src,assume_unique=True)
    feedback=LocalFeedback(assembly,a.u) if assembly is not None else None
    if feedback is not None:
        cells=cells[~a.apl[cells]]
    inputs=dict(zip(source_ticks,ordered,strict=True))
    if len(inputs)!=len(ordered):
        raise ValueError('expected distinct ticks')
    ring=[np.empty(0,np.int64) for _ in range(DELAY)]
    n=len(a.ids)
    v=np.full(n,REST)
    g=np.zeros(n)
    inbox=np.zeros(n)
    ready=np.zeros(n,np.int64)
    counts=np.zeros(n,np.int64)
    relays=a.groups['ALPN']
    teachers=a.groups['PPL101']
    monitored=set(teachers)
    trains={int(a.ids[i]):[] for i in teachers}
    first_relays=None
    first_APL_input=None
    for t in range(end):
        slot=t%DELAY
        arrived=ring[slot]
        inbox.fill(0.)
        if first_APL_input is None and np.any(a.to_apl[arrived]):
            first_APL_input=t
        if feedback is not None:
            feedback.advance(t,arrived,inbox)
        fired=advance(t,arrived,a.offsets,a.dst,a.weight[mode],cells,v,g,ready,inbox)
        if first_relays is None and len(fired):
            capture=np.intersect1d(relays,fired,assume_unique=True)
            if len(capture):
                first_relays=dict(tick=t,bodies=a.ids[capture].tolist())
                monitored.update(capture)
                trains.update({int(a.ids[i]):[] for i in capture})
        counts[fired]+=1
        for j in monitored.intersection(fired):
            trains[int(a.ids[j])].append(t)
        ring[slot]=np.sort(np.append(fired,inputs[t])) if t in inputs else fired
    return dict(first_ALPN=first_relays,first_APL_input=first_APL_input,
        active={k:int(np.count_nonzero(counts[y])) for k,y in a.groups.items()},
        spikes={k:int(counts[y].sum()) for k,y in a.groups.items()},
        teachers_and_first_ALPN=trains)


def run(root,graph,mapping):
    a=anatomy(graph)
    rows=records(root,json.loads(Path('tools/publish/local_session_20261229.json').read_text()))
    control=json.loads(Path('reports/antenna_isolation.json').read_text())
    aff=a.groups['TRN_VP2']
    a.to_apl=np.zeros(len(a.ids),bool)
    for j in a.groups['APL']:
        a.to_apl[a.incoming.src[a.incoming.ptr[j]:a.incoming.ptr[j+1]]]=True
    a.to_apl&=(a.u!=0)
    row=rows['point']
    end=len(row['volts'])
    if control['graph']!=GRAPH or len(rows['spatial']['volts'])!=end:
        raise ValueError('mismatched history')
    ref=control['point']['first']
    last=ref['first_VP2_emission']
    sources=[int(j) for j in aff if last in ref['VP2_and_PPL101'][str(a.ids[j])]]
    probe=AristaTonicProbe(a.ids,allocation='per_arista')
    rates=probe.target_hz(row['context']['heat'][1])
    rate=sum(dict(zip(aff,rates,strict=True))[i] for i in sources)
    timing=[last-round(k*1000/(DT_MS*rate)) for k in range(len(sources)-1,-1,-1)]
    if min(timing)<0 or last+DELAY>=end:
        raise ValueError('phase control does not fit the reference')
    cases=[]
    assembly=None
    for order in permutations(sources):
        point=response(a,order,timing,end,'point')
        if point['first_APL_input'] is None:
            spatial='equal by zero input to both APLs'
        else:
            if assembly is None:assembly=bind(a.incoming,mapping)
            spatial=response(a,order,timing,end,'spatial',assembly)
        cases.append(dict(order=[int(a.ids[i]) for i in order],point=point,spatial=spatial))
    return dict(graph=GRAPH,dt_ms=DT_MS,emission_ticks=timing,arrival_ticks=[t+DELAY for t in timing],
        end_exclusive=end,aggregate_rate_Hz=rate,
        unreset_linear_trace_area_fraction_to_end=[1-B**(end-t-DELAY) for t in timing],
        PPL101_ids=a.ids[a.groups['PPL101']].tolist(),
        simultaneous_PPL101={m:control[m]['first']['groups']['PPL101']['spikes']
                            for m in rows},permutations=cases,
        measured_phases=False,full_graph_intervention=False)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
