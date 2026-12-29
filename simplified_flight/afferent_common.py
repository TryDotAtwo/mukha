"""One feasible-set control and a necessary sensory interval for surviving rows.

This is a two-layer network intervention, not a complete recurrent run.
Every route observes the same forced spike train. Every other transmission
keeps its recorded timing, including relay inputs via longer paths.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from .afferent_recovery import (A,B,C,REST,THRESHOLD,REFRACTORY,DELAY,GRAPH_ID,
    SUSTAINED,DT_MS,Topology,FlightVision,AristaTonicProbe,BASE,chemistry,
    assign,depolarization,published,histories,predecessor,envelope)
from .thermal_escape_replay import RESET


def spikes(arrival):
    """Ordinary ready/drop/reset order for a point cell with no other input."""
    t0=0
    v,g=REST,0.
    events=[]
    peak=REST
    for t,d in enumerate(arrival):
        if t<t0:
            continue
        v=REST+A*(v-REST)+C*g
        peak=max(peak,v)
        if v>THRESHOLD:
            events.append(t)
            t0=t+REFRACTORY
            v,g=RESET,0.
        else:
            g=B*g+d
    return np.array(events,dtype=np.intp),float(peak)


def attainable(a,unit,blocked,events,n,y,S,relays):
    if blocked.intersection(relays|{y}):
        raise ValueError(('uncontrolled nonpoint drive',sorted(blocked.intersection(relays|{y}))))
    S=set(S)
    order=sorted(relays)
    times=defaultdict(list)
    for t,x in events:
        times[int(x)].append(int(t))
    history={x:np.asarray(tt,np.intp) for x,tt in times.items()}
    empty=np.array([],np.intp)
    def recorded(x):
        return history.get(x,empty)

    def incoming(target,replace):
        arr=np.zeros(n)
        changed={}
        # Preserve the published source order even for the substituted
        # events and every coincident inhibitory contribution.
        for x,e,m in a.inputs(target):
            w=unit[a.lookup[x]]*m
            if w:
                if x in replace:
                    changed[x]=float(w)
                src=replace.get(x,recorded(x))
                t=src+DELAY
                arr[t[t<n]]+=w
        return arr,changed

    for x in order+[y]:
        if not np.array_equal(spikes(incoming(x,{})[0])[0],recorded(x)):
            raise ArithmeticError(('pre-intervention replay',x))
    original={x:empty for x in S}
    fixed={x:incoming(x,original) for x in order}
    background,motor_weights=incoming(y,original|{x:empty for x in relays})
    def coherent(schedule):
        replay={x:spikes(incoming(x,schedule)[0])[0] for x in order}
        motors,peak=spikes(incoming(y,schedule|replay)[0])
        return dict(motor=motors.tolist(),peak_mv=peak,
                    relay_spikes={x:tt.tolist() for x,tt in replay.items()})

    lo=REFRACTORY+1
    all_ready=np.arange(1,n,lo,dtype=np.intp)
    full=coherent({x:all_ready for x in S})
    lag=np.arange(n)
    kernel=C*(A**lag-B**lag)/(A-B)
    base=depolarization(background)
    def bound(spacing,necessity=False):
        delivered=np.zeros(n)
        for j in range(1,n):
            delivered[j]=max(delivered[j-1],kernel[j]+delivered[max(0,j-spacing)])
        effects={}
        for x,w in motor_weights.items():
            if w<=0:
                continue
            if x in S:
                effects[x]=w*np.r_[np.zeros(DELAY),delivered[:n-DELAY]]
            else:
                current,inputs=fixed[x]
                p=predecessor(current,sum(max(0.,v) for v in inputs.values()),kernel,delivered)
                effects[x]=w*envelope(p,kernel)
        value=base+sum(effects.values())
        if necessity:
            return {x:float(np.max(value-effect)) for x,effect in effects.items()}
        return float(value.max())

    removed=bound(lo,True)
    low=bound(lo)
    high=bound(n)
    # Larger spacing only removes admissible schedules in this relaxation.
    hi=n
    if low>THRESHOLD and high<=THRESHOLD:
        while hi-lo>1:
            mid=(hi+lo)//2
            result=bound(mid)
            if result>THRESHOLD:
                lo,low=mid,result
            else:
                hi,high=mid,result
    return dict(types={x:a.kind[x] for x in sorted(S|relays|{y})},
                weights=motor_weights,relay_inputs={x:fixed[x][1] for x in order},
                baseline_match=True,common_first_ready_control=full,
                upper_without_each_positive_delivery_mv=removed,
                interval_ticks=[lo,hi],upper_at_endpoints_mv=[low,high],
                finite_spacing_cut=hi-lo==1 and low>THRESHOLD>=high)

def run():
    parent=json.loads(Path('reports/afferent_access.json').read_text())
    if (parent['graph']!=GRAPH_ID or tuple(parent['parent'])!=SUSTAINED
        or parent['dt_ms']!=DT_MS or parent['spacing']!=REFRACTORY+1
        or parent['delay']!=DELAY or parent['threshold_mv']!=THRESHOLD):
        raise ValueError('incompatible recorded bound')
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,vision,paths,_=published(root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    heat,_=AristaTonicProbe(a.ids,allocation='per_arista').project(0,BASE,1)
    heat=set(map(int,a.ids[heat]))
    top=None
    second=json.loads(Path('reports/afferent_recovery.json').read_text())
    records={}
    for meta,data in histories():
        if top is None:
            top=Topology(a,paths,vision,labels,on_path='relay',vertical='bilateral',
                         l2_return_to=list(map(int,data['receptor_ids'])))
        name=meta['name']
        blocked=heat|{int(a.ids[t]) for op in top.operators for t in op[1]}
        blocked|=set(map(int,data['receptor_ids']))|set(map(int,a.ids[top.continuous]))
        if meta['graded_pairs']!=top.owned or RESET!=REST:
            raise ValueError('different wiring or reset')
        for key,trial in second['histories'][name].items():
            orig=parent['histories'][name]['interventions'][key]
            for b,row in trial['motors'].items():
                if row['first_not_excluded'] is None:
                    continue
                selected=orig['motors'][b]
                report=attainable(a,unit,blocked,data['events'],meta['end_tick'],int(b),
                                  set(orig['sources']),set(selected['allowed_relays']))
                report.update(arm=name,projection=key,target=int(b))
                records[name+'/'+key+'/'+b]=report
                print('COMMON_TRAIN',json.dumps(report,allow_nan=False),flush=True)
    if not records:
        raise ValueError('missing unresolved projection')
    Path('common.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
