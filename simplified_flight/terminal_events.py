"""Necessary conditions for an event-based memory at the output synapses."""
from collections import Counter,defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .bilateral_tibia import primary_pools
from .leg_sources import all_histories,conditional,CLOCK,LABELS,fetch,published,GRAPH_ID
from .vertical_archives import read_archive
from .thermal_escape_replay import REFRACTORY,DELAY
from .thermal_access import NONREFRACTORY_ID
from .pitch_response import assign

EXCHANGE=('https://github.com/TryDotAtwo/mukha/releases/download/pitch-exchange-20261226/pitch-exchange.zip',
          '954ea2305fdb1c73f35c29b37813d27be72ae7860109cd773706ac46365b09de')
# Named edges from the earlier optical exercise, not a choice made from these responses.
OLD=((10045,815678),(13805,810098),(11043,10045))
AMINES=('dopamine','octopamine','serotonin')


def main():
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,_,_=published(root)
    fetch(CLOCK,LABELS,root)
    spec,source,labels,lock=conditional(root,a,root)
    motors=sum(primary_pools(a.ids),())
    targets=sorted(set(motors)|{y for x,y in OLD}|{NONREFRACTORY_ID})
    edges={(x,y):(int(e),int(n)) for y in targets for x,e,n in a.inputs(y)}
    sources={x for x,y in edges}|set(targets)
    def chem(b):return source[a.lookup[b]]
    print('EXCEPTION',NONREFRACTORY_ID,a.kind[NONREFRACTORY_ID],chem(NONREFRACTORY_ID))
    annotations={int(b):[a.kind[b],chem(b)] for b in sources}
    def histories():
        for record in all_histories(spec,labels):yield (*record,0)
        with read_archive(EXCHANGE) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/exchange.json')):
                info=json.loads(z.read(name))
                if info['context']['graph']!=GRAPH_ID:raise ValueError('exchange context')
                variant=info['context']['condition'].split('-',1)[1]
                unit,_=assign(a,root,spec,labels,lock,variant)
                with np.load(BytesIO(z.read(name[:-4]+'npz'))) as series:
                    for arm in ('contingent','yoked'):
                        n=round(len(info['commands'][0])*info['context']['vehicle_dt_s']/info['context']['dt_s'])
                        start=round(info['context']['heating'][0]/info['context']['dt_s'])
                        yield name.split('/')[0]+'_'+arm,n+start,series[arm+'_events'],unit,start
    results={}
    for key,n,events,unit,start in histories():
        if key in results or len(events) and (events[0,0]<start or events[-1,0]>=n):raise ValueError(key)
        by=defaultdict(list)
        for t,b in events:
            if int(b) in sources:by[int(b)].append(int(t))
        # Arrival is read after testing the old voltage. An arrival on a
        # postsynaptic spike tick is cleared by reset. G influences v next tick.
        outcome={}
        for (x,y),(edge,contacts) in edges.items():
            if x not in by:continue
            emitted=by[x]
            post=by.get(y,[])
            def retained(t):
                if t>=n-1 or (start and t<start+REFRACTORY):return False
                return not any(j<=t and (t==j or y!=NONREFRACTORY_ID and t-j<REFRACTORY) for j in post)
            delivered=[t+DELAY for t in emitted if retained(t+DELAY)]
            paired=bool(post and emitted[0]<post[-1])
            if delivered or paired or (x,y) in OLD:
                outcome[str(edge)]=[int(x),int(y),contacts,float(unit[a.lookup[x]]),len(emitted),len(post),
                                    delivered,paired]
        results[key]=dict(start=start,stop=n,events={int(b):r for b,r in by.items()},inputs=outcome)
    for pair in OLD:
        if pair not in edges:print('ROUTE_MISSING',pair);continue
        edge,_=edges[pair]
        rows=[j['inputs'].get(str(edge)) for j in results.values()]
        print('OLD_PATH',pair,edge,len(rows),sum(r is not None for r in rows),
              sum(bool(r and r[6] and r[3]) for r in rows),sum(bool(r and r[7]) for r in rows))
    summary={}
    for y in motors:
        candidates={x for x,z in edges if z==y}
        direct=Counter(chem(x) for x in candidates if chem(x) in AMINES)
        active=Counter()
        prepost=Counter()
        coupled=Counter()
        emitting=0
        for hist in results.values():
            emitting+=bool(hist['events'].get(y))
            active.update(x for x in candidates if chem(x) in AMINES and x in hist['events'])
            for x,z,n,u,_,_,arrival,pair in hist['inputs'].values():
                if z==y and u and pair:
                    prepost[x]+=1
                    if arrival:coupled[x]+=1
        summary[y]=dict(presynaptic=len(candidates),emitting=emitting,amines=direct,
                        active_amine=active,prepost=prepost,prepost_with_transmission=coupled)
        print('TERMINAL',y,len(candidates),emitting,len(prepost),len(coupled),dict(direct),dict(active))
    output=Path('vertical')
    output.mkdir(exist_ok=True)
    (output/'terminals.json').write_text(json.dumps(dict(graph=GRAPH_ID,rows=results,summary=summary,
        annotations=annotations,input_fields=['pre','post','contacts','mv_per_contact','emitted','posts',
                                             'retained_arrival_ticks','pre_before_post']),
        default=lambda x:x.item(),allow_nan=False)+'\n')


if __name__=='__main__':main()
