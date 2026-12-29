"""Time-respecting point ancestry of the first gamma KC.

The recorded backwards set retains both signs, earlier resets, and all
arrivals which might have reached voltage in time. The test then
unclamps every row in that set for the entire prefix. Missing afferents
are silent in this restricted circuit. No claim of a full-graph deletion.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from .flight_reinforcement import AristaTonicProbe
from .teacher_inputs import records,layout,family
from .thermal_escape_replay import A,B,C,DELAY,DT_MS,REST,RESET,THRESHOLD,REFRACTORY,GRAPH


def ancestors(targets,times,ptr,src,units):
    """Return the last demanded spike for each point source."""
    todo=list(targets)
    used={}
    while todo:
        y,t=todo.pop()
        if t<=used.get(y,-1):
            continue
        used[y]=t
        for i in src[ptr[y]:ptr[y+1]]:
            if i not in times or not units[i]:
                continue
            for q in reversed(times[i]):
                if q+DELAY<t:
                    todo.append((int(i),q))
                    break
    return used


def simulate(rows,end,drive):
    n=len(rows)
    v=np.full(n,REST)
    g=np.zeros(n)
    ready=np.zeros(n,np.int64)
    queue=np.zeros((DELAY,n),bool)
    spikes=np.zeros((end,n),bool)
    init=np.full(n,-1)
    first_v=np.full(n,np.nan)
    for t in range(end):
        active=t>=ready
        v[active]=REST+A*(v[active]-REST)+C*g[active]
        fired=active&(v>THRESHOLD)
        first=fired&(init<0)
        first_v[first]=v[first]
        init[first]=t
        slot=queue[t%DELAY]
        g[active]*=B
        if slot.any():
            for y,pairs in enumerate(rows):
                if active[y]:
                    value=0.
                    for i,w in pairs:
                        if slot[i]:
                            value+=w
                    g[y]+=value
        slot[:]=fired
        spikes[t]=fired
        v[active]+=drive[active]
        g[fired]=0.
        v[fired]=RESET
        ready[fired]=t+REFRACTORY
    return spikes,first_v


def run(root,graph):
    inputs=json.loads(Path('tools/publish/local_session_20261229.json').read_text())
    row=records(root,inputs)['point']
    temp=row['context']['heat'][1]
    ids,ptr,src,w,kinds,units=layout(graph)
    ix={int(b):i for i,b in enumerate(ids)}
    cells=[(int(t),ix[int(b)]) for t,b in row['events']]
    first=min(t for t,i in cells if family(kinds[i] or '')=='KCg')
    targets=[(i,t) for t,i in cells if t==first and family(kinds[i] or '')=='KCg']
    times=defaultdict(list)
    for t,i in cells:
        if t<=first:
            times[i].append(t)
    if any(x!=sorted(set(x)) for x in times.values()):
        raise ValueError('noncanonical emissions')
    if any(t<first for i,seq in times.items() if (kinds[i] or '').startswith('KC') for t in seq):
        raise ValueError('would also need the local emission rule')
    used=ancestors(targets,times,ptr,src,units)
    aff,kicks=AristaTonicProbe(ids,allocation='per_arista').project(0,temp,first+1)
    nodes=sorted(set(used)|set(aff))
    local={int(x):j for j,x in enumerate(nodes)}
    rows=[[(local[int(src[e])],w[e]*units[src[e]]) for e in range(int(ptr[y]),int(ptr[y+1]))
           if src[e] in local and units[src[e]]] for y in nodes]
    stimulus=np.zeros(len(nodes))
    stimulus[[local[i] for i in aff]]=kicks
    expected=np.zeros((first+1,len(nodes)),bool)
    demand=np.zeros_like(expected)
    for j,i in enumerate(nodes):
        expected[times[i],j]=True
        demand[:used.get(i,-1)+1,j]=True
    def events(arr):
        return [[int(t),int(ids[nodes[j]])] for t,j in np.argwhere(arr)]
    def compare(given):
        observed,voltage=simulate(rows,first+1,given)
        err=observed!=expected
        return dict(events=int(observed.sum()),demanded_mismatches=int((err&demand).sum()),
                    prefix_mismatches=int(err.sum()),first_demanded_error=next(
                    (dict(tick=int(t),body=int(ids[nodes[j]]),kind=kinds[nodes[j]],
                          expected=bool(expected[t,j])) for t,j in np.argwhere(err&demand)),None),
                    first_gamma_targets={int(ids[i]):dict(ticks=np.flatnonzero(
                     observed[:,local[i]]).tolist(),pre_reset_mV=float(voltage[local[i]])
                     if np.isfinite(voltage[local[i]]) else None) for i,t in targets},
                    coincident=int((observed&expected).sum()))
    roots={}
    for i in used:
        if not any(j in times and units[j] and times[j][0]+DELAY<times[i][0]
                   for j in src[ptr[i]:ptr[i+1]]):
            roots[int(ids[i])]=dict(kind=kinds[i],tick=times[i][0],physical_VP2=i in aff)
    return dict(graph=GRAPH,dt_ms=DT_MS,first_gamma_tick=first,
        fixed_stimulus_C=temp,allocation='per_arista',history='point',full_graph=False,
        recorded_events=int(expected.sum()),demanded_events=int((expected&demand).sum()),
        rows=len(nodes),demanded_bodies=len(used),nonzero_pairs=sum(map(len,rows)),
        roots=roots,types=dict(Counter((kinds[i] or 'untyped') for i in used)),
        projected_ambient=compare(stimulus),no_drive=compare(np.zeros_like(stimulus)),
        demanded_spikes=events(expected&demand))


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
