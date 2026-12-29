"""First γ subthreshold voltage and direct KC→γ dependence at fixed external input."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

from .kc_lateral import prepare, schedules, simulate, records, bind
from .thermal_escape_replay import A,B,C,DELAY,DT_MS,GRAPH,REST,THRESHOLD


class FirstKC:
    def __init__(self,a,times):
        self.a=a
        self.first,self.bodies=next((t,x[a.gamma[x]]) for t,(x,_) in enumerate(times)
                                     if a.gamma[x].any())
        # The earliest possible consequence of KC output is transmission
        # after DELAY steps. The inbox enters g on arrival and V one tick later.
        self.first_kc=next(t for t,(x,_) in enumerate(times) if a.kc[x].any())
        if self.first>=self.first_kc+DELAY+1:
            raise ValueError('first gamma may have a recurrent KC contribution')
        self.edges={}
        self.parts=defaultdict(list)
        self.vpre={}
        graph=a.incoming
        for y in self.bodies:
            self.edges[y]={graph.src[j]:int(graph.weights[j]) for j in
                           range(graph.ptr[y],graph.ptr[y+1])}

    def sample(self,t,arrived,inbox,v,g):
        if t==self.first:
            for y in self.bodies:
                self.vpre[y]=REST+A*(v[y]-REST)+C*g[y]
        # An arrival at t first affects the threshold at t+1.
        lag=self.first-t
        if lag<=0:
            return
        factor=C*(A**lag-B**lag)/(A-B)
        for y in self.bodies:
            if inbox[y]:
                self.parts[y,None].append((t,factor*inbox[y]))
            for x in arrived:
                w=self.edges[y].get(x)
                if w and self.a.u[x]:
                    self.parts[y,x].append((t,factor*w*self.a.u[x]))

    def report(self):
        table={}
        a=self.a
        for y in self.bodies:
            sources=[]
            for (cell,x),q in self.parts.items():
                if cell!=y:
                    continue
                item=dict(body=None if x is None else int(a.ids[x]),
                          kind='APL_cable' if x is None else a.kinds[x],
                          contacts=None if x is None else self.edges[y][x],
                          nonzero_arrival_ticks=len(q),first_arrival=q[0][0],
                          mV=math.fsum(item[1] for item in q))
                sources.append(item)
            delta=math.fsum(q['mV'] for q in sources)
            v=self.vpre[y]
            if not v>THRESHOLD:
                raise ArithmeticError('first threshold not reproduced')
            table[int(a.ids[y])]=dict(first_tick=self.first,first_KC_tick=self.first_kc,
                threshold_mV=THRESHOLD,pre_reset_mV=v,linear_sum_mV=delta,
                residual_mV=(v-REST)-delta,
                signed_contributors=sorted(sources,key=lambda item:-abs(item['mV'])))
        return table


def run(root,graph,mapping):
    manifest=json.loads(Path('tools/publish/local_session_20261229.json').read_text())
    rows=records(root,manifest)
    a=prepare(graph)
    result=dict(graph=GRAPH,dt_ms=DT_MS,withheld_positive=a.meta['KC_to_gamma'],
                fixed_external_events=True,full_network_intervention=False)
    for mode,row in rows.items():
        times=schedules(a,row)
        watch=FirstKC(a,times)
        assembly=bind(a.incoming,mapping) if mode=='spatial' else None
        out=simulate(a,mode,'KC_to_gamma',row,times,assembly,watch.sample)
        if out['groups']['KCg']['first_tick']!=watch.first:
            raise ArithmeticError('intervention preceded the first possible divergence')
        out['first_threshold']=watch.report()
        result[mode]=out
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
