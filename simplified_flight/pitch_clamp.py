"""A controlled intervention on transmission, never a treatment or a pilot."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .live_thermal_bench import (
    GRAPH_ID,DT_S,FlightVision,Topology,MOTOR_BODIES,SPRING_REFERENCES_RAD,
    EmbodiedFlight,PitchBench,_SilentPilot,body,build,conditional,profile,published,source_body)
from .pitch_response import compare,motors
from .vertical_archives import fetch,RESPONSE


class PointClamp:
    """Clamp one annotated population to its own occluded outgoing spikes.

    The control has the same absolute clock. Leave self, recurrence and
    coincident contributions in place. Do not clamp a graded emitter here.
    """
    def __init__(self,a,top,kind,events):
        self.select=np.array([a.kind[int(b)]==kind for b in a.ids],bool)
        if not self.select.any() or any(np.any(self.select[src]) for src,_,_,_ in top.operators):
            raise ValueError('missing or mixed transmitter class')
        schedule={}
        for t,b in events:
            i=a.lookup[int(b)]
            if self.select[i]:
                schedule.setdefault(int(t),[]).append(i)
        self.table={t:np.array(sorted(group),np.intp) for t,group in schedule.items()}
        self.difference=[]

    def replace(self,t,slot,used):
        original=slot[:used]
        change=self.select[original]
        group=self.table.get(t)
        if not np.any(change) and group is None: return used
        if group is None: group=np.empty(0,np.intp)
        if np.array_equal(original[change],group): return used
        self.difference.append([t,original[change].tolist(),group.tolist()])
        accepted=np.sort(np.concatenate((original[~change],group)))
        if len(accepted)>len(slot) or np.any(accepted[1:]<=accepted[:-1]):
            raise ValueError('invalid frontier')
        slot[:len(accepted)]=accepted
        return len(accepted)


def run(root,folder,out,condition):
    stem='pitch_response-'+condition+'/'
    fetch(RESPONSE,(stem+'response.json',stem+'response.npz'),folder)
    parent=json.loads((folder/'response.json').read_text())
    if (parent['graph']!=GRAPH_ID or parent['condition']!=condition or parent['dt_s']!=DT_S
            or parent['induction'] is not False):
        raise ValueError('wrong recording')
    arm,variant=condition.split('-',1)
    a,_,paths,_=published(root)
    spec,original,labels,lock=conditional(folder,a,root)
    unit=profile(spec,labels,variant)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    xml=source_body(root)
    neutral=EmbodiedFlight(PitchBench(0.),body(xml,0),_SilentPilot(),(5.,3.))
    top=Topology(a,paths,vision,original)
    n=parent['ticks']
    steps,d=divmod(n,neutral.neural_ticks)
    if d or spec!=parent['profile'] or top.owned!=parent['graded_pairs']: raise ValueError('context')
    angles=sorted(SPRING_REFERENCES_RAD)
    data={}
    # Discovery on the open-vs-open comparison defines a type, not a body ID.
    population,={r[1] for r in parent['opposite']['first']}
    summary=dict(condition=condition,source=RESPONSE,graph=GRAPH_ID,kind=population,ticks=n,
                 induction=False,dt_s=DT_S,episodes={},sites={})
    with np.load(folder/'response.npz') as z:
        monitor=z['monitor'].tolist()
        blind=z['blind_events']
        null=motors({'events':blind})
        def exterior(events):
            return events[np.fromiter((a.kind[int(b)]!=population for t,b in events),bool,len(events))]
        outside=exterior(blind)
        data['monitor']=np.array(monitor)
        for angle in angles:
            k=str(angle)
            if parent['episodes'][k]['mechanics']['identical_motor']:
                continue
            clamp=PointClamp(a,top,population,blind)
            rows,cost=build(a,vision,top,unit,neutral.eyes,xml,angle,arm,steps,monitor,transmission=clamp)
            if not clamp.difference: raise ValueError('no treated spikes')
            first=clamp.difference[0][0]
            live=rows['events']
            original=z[k+'_events']
            if not np.array_equal(live[live[:,0]<=first],original[original[:,0]<=first]):
                raise ArithmeticError('uncontrolled pre-intervention divergence')
            ext=compare(a,exterior(live),outside,unit,summary['sites'])
            spike=motors(rows)
            diff=dict(clamp_ticks=len(clamp.difference),first=first,
                      active_sources=int(clamp.select.sum()),outside=ext,spikes=len(live),
                      motor=spike.tolist(),open_motor=motors({'events':original}).tolist(),
                      blind_motor=null.tolist(),equal_open=bool(np.array_equal(spike,motors({'events':original}))),
                      equal_blind=bool(np.array_equal(spike,null)),seconds=cost)
            print('CLAMP',condition,k,population,first,len(clamp.difference),ext['changes'],
                  ext.get('first',[])[:4],diff['equal_blind'],diff['equal_open'],flush=True)
            print('TRAINS',k,diff['open_motor'],diff['motor'],diff['blind_motor'],flush=True)
            summary['episodes'][k]=diff
            diff['queue_changes_graph_indices']=clamp.difference
            for field,x in rows.items():
                data[k+'_'+field]=x
    out.mkdir(exist_ok=True)
    (out/'clamp.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'clamp.npz',**data)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'),os.environ['BACKGROUND'])
