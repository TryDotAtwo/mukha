"""Acute, induction-off heat transfer using the earlier signed point profile."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .flight_reinforcement import AristaTonicProbe, DT_S, VP2
from .point_frontier import Pulse, Routes, chemistry
from .refire_access import motor_roster
from .retinal_vertical import GRAPH_ID, published
from .thermal_access import NONREFRACTORY_ID, NONREFRACTORY_ROW, PPL, MOTOR_ROUTE
from .thermal_escape_replay import NODES, RIGHT_EDGES, LEFT_EDGES, REST
from .thermal_recruitment_boundary import DELAY, run_point
from .thermal_relay_bound import TARGETS


# Fixed historical thermal window from resident_thermal_tibia_check.run,
# without a scheduled test spike on a knee or a descending cell.
PARENT_S, PROBE_S=.070,.020
BASE, WARM=25.,30.
CHAIN=(10736,11504,11455,10360,800539,810098)


def profile(spec,labels,variant):
    association={**spec['shared_assumptions'],'unclear':spec['variants'][variant]}
    return np.array([association[x]*spec['weight_mv_per_contact'] for x in labels],float)


def first(rows,body):
    times=rows[rows[:,1]==body,0]
    return int(times[0]) if len(times) else None


def run(root,out):
    a,_,_,_=published(root)
    spec,labels,lock=chemistry(a,root)
    for x,y,w,e in (*LEFT_EDGES,*RIGHT_EDGES):
        if (a.ids[a.src[e]]!=x or not a.ptr[a.lookup[y]]<=e<a.ptr[a.lookup[y]+1] or a.weights[e]!=w):
            raise ValueError('wrong anatomical edge')
    if a.ids[NONREFRACTORY_ROW]!=NONREFRACTORY_ID:
        raise ValueError('unexpected binary exception')
    route=Routes(a)
    motor=motor_roster(a,'R')
    legs=set().union(*motor.values())
    aff={b for _,b,_ in VP2}
    eyes=set(b for b in a.kind if a.kind[b] in ('DNp22','VS'))
    named=sorted(set(NODES)|legs|aff|set(TARGETS)|set(PPL)|set(MOTOR_ROUTE)|set(CHAIN)|
                 {x for _,x,_,_ in RIGHT_EDGES}|eyes)
    read=np.array([a.lookup[b] for b in named])
    start,steps=[round(t/DT_S) for t in (PARENT_S,PROBE_S)]
    bridge=AristaTonicProbe(a.ids,allocation='per_arista')
    idx,cool=bridge.project(0,BASE,start)
    same,warm=bridge.project(start,WARM,steps)
    if not np.array_equal(idx,same):
        raise ValueError('different channels')
    left=np.array([s=='L' for _,_,s in VP2])
    variants=list(spec['variants'])
    report=dict(graph=GRAPH_ID,bodies=len(a.ids),pairs=len(a.src),layout=route.layout,
        point_only=True,induction=False,chemistry=lock,profile=spec['shared_assumptions'],
        variants=spec['variants'],unit_mv=spec['weight_mv_per_contact'],dt_s=DT_S,start=start,steps=steps,
        allocation=bridge.allocation,rest_mv=REST,monitors={b:[a.kind[b],labels[a.lookup[b]]] for b in named},
        motor=motor,results={})
    data=dict(readout_body=np.array(named),source_body=a.ids[idx],ambient=cool,warm=warm)
    print('SIGN_PROFILE',route.layout,spec['weight_mv_per_contact'],
          {b:labels[a.lookup[b]] for b in sorted(aff|set(CHAIN))},flush=True)
    for variant in variants:
        t0=perf_counter()
        gain=profile(spec,labels,variant)
        parent=Pulse(route,gain,[NONREFRACTORY_ROW])
        common,voltage,current=parent.window(0,idx,np.broadcast_to(cool,(start,len(idx))),read)
        if common.size or np.any(current):
            raise ValueError('expected quiet common history for 70 ms')
        results={}
        seen=set()
        target=10736
        for condition,stimulus in [('sham',cool),('warm',warm),('left',np.where(left,warm,cool)),
                                   ('right',np.where(left,cool,warm))]:
            flight=parent.fork()
            events,v,g=flight.window(start,idx,np.broadcast_to(stimulus,(steps,len(idx))),read)
            seen.update(map(int,events[events[:,0]+DELAY<start+steps,1]))
            events[:,1]=a.ids[events[:,1]]
            counts=Counter(map(int,events[:,1]))
            targets=sorted(set(counts)-aff)
            path=[(b,first(events,b)) for b in CHAIN]
            inputs=[(b,first(events,b)) for b in sorted(aff)]
            result=dict(spikes=len(events),active=len(counts),first_inputs=inputs,chain_first=path,
                        noninput_spikes=sum(counts[x] for x in targets),
                        noninput_cells=len(targets),noninput_types=dict(Counter(str(a.kind[x]) for x in targets)),
                        first_by_readout={b:first(events,b) for b in named},
                        motor=sorted(set(counts)&legs),teachers=sorted(set(counts)&set(PPL)))
            # Scalar first-hop comparison up to the first additional current.
            drive=np.zeros(steps)
            for pre,post,w,e in LEFT_EDGES:
                if post==target:
                    use=events[:,1]==pre
                    np.add.at(drive,events[use,0]-start,w*gain[a.lookup[pre]])
            expected=run_point(drive)[1]
            result['isolated_first_tick']=int(expected[0]+start) if expected else None
            result['thermal_contact_mv']=float(drive.sum())
            if condition=='warm' and not np.any(drive):
                raise ValueError('missing left warm response')
            print('PULSE',variant,condition,len(events),len(targets),inputs,path,
                  'scalar',result['isolated_first_tick'],'PPL',result['teachers'],'motor',result['motor'],flush=True)
            results[condition]=result
            for name,arr in [('events',events),('voltage',v),('current',g)]:
                data[f'{variant}_{condition}_{name}']=arr
        unclear=sorted(int(a.ids[i]) for i in seen if labels[i]=='unclear')
        report['results'][variant]=dict(arms=results,unclear_before_end=unclear,
                seconds=perf_counter()-t0)
        print('PULSE_TIME',variant,report['results'][variant]['seconds'],'unclear',len(unclear))
        if variant==variants[0] and not unclear:
            report['same_by_causality']=variants[1:]
            break
    out.mkdir(exist_ok=True)
    (out/'pulse.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'pulse.npz',**data)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
