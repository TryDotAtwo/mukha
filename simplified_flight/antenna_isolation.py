"""Afferent isolation and the ordinary impulse at the first thermal relay."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from .antenna_ambient import anatomy,simulate,schedules,bind,records
from .thermal_escape_replay import A,B,C,REST,THRESHOLD,DT_MS,GRAPH
from .flight_reinforcement import VP2


def unitary(a):
    # h(d)=C*(A**d-B**d)/(A-B). For 0<B<A<1 the derivative
    # changes sign just once. Restrict to the two neighbouring ticks.
    d=math.log(math.log(B)/math.log(A))/math.log(A/B)
    def kernel(t):
        return C*(A**t-B**t)/(A-B)
    at=max((math.floor(d),math.ceil(d)),key=kernel)
    result={}
    for i,b,side in VP2:
        if a.u[i]<=0 or a.ids[i]!=b:
            raise ValueError('not an excitatory VP2 hypothesis')
        ix=np.arange(a.offsets[i],a.offsets[i+1])
        ix=ix[~np.isin(a.dst[ix],a.groups['TRN_VP2'])]
        peaks=a.weight['point'][ix]*kernel(at)
        candidates=[]
        for j in np.flatnonzero(peaks>THRESHOLD-REST):
            edge=ix[j]
            y=a.dst[edge]
            w=a.weight['point'][edge]
            first=next(t for t in range(1,at+1) if w*kernel(t)>THRESHOLD-REST)
            candidates.append(dict(body=int(a.ids[y]),kind=a.kinds[y],
                                   contacts=int(round(w/a.u[i])),
                                   free_peak_mV=float(peaks[j]),ticks_after_arrival=first))
        result[b]=dict(side=side,unit_mV=a.u[i],
             min_contacts=math.floor((THRESHOLD-REST)/(a.u[i]*kernel(at)))+1,
             unreset_max_mV=float(max(peaks,default=0.)),suprathreshold=candidates)
    return dict(wave_peak_lag_ticks=at,first_relay_only=True,afferents=result)


def run(root,graph,mapping):
    a=anatomy(graph)
    rows=records(root,json.loads(Path('tools/publish/local_session_20261229.json').read_text()))
    result=dict(graph=GRAPH,dt_ms=DT_MS,intervention='VP2 somatic isolation',
                point_kernel=unitary(a),full_graph_intervention=False,
                all_VP2_emissions_recorded=True)
    for mode,row in rows.items():
        assembly=bind(a.incoming,mapping) if mode=='spatial' else None
        times=schedules(a,row)
        result[mode]={}
        for case,external in [('isolated',True),('first',False)]:
            result[mode][case]=simulate(a,mode,row,times,assembly,True,external,vp2=case)
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
