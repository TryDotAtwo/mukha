"""One fixed full-field challenge of the live point / graded boundary.

Compare voltage, not calcium, with the polarity in Behnia et al., Fig. 2A.
Stop at the first point event if the silent-regime premise fails. In that
case, report the actual event and only the unambiguous preceding interval.
"""
from pathlib import Path
import json

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .l1_on import TARGETS
from .live_signed_point import Topology,LivePoint
from .pitch_response import assign
from .plant import RocketPlant
from .point_frontier import chemistry
from .resident_ort_pilot import AdaptedFlightVision
from .retinal_vertical import GRAPH_ID,published
from .thermal_escape_replay import DT_MS,REST,A,THRESHOLD

FLASH_MS=200     # first full-field flash in Fig. 2A (light from dark)
INTERVALS=2      # equal duration stimulus and recovery for this diagnostic


def optical(vision):
    def frame(fraction):
        image=np.full(vision.image_shape,fraction,np.float32)
        return EyeFrame(0,image,image)
    mapper=AdaptedFlightVision(vision,frame(0.),baseline_scope='dark, binocular full field')
    idx,high=mapper.project(frame(1.))
    j,low=mapper.project(frame(0.))
    known=vision.registered_mask()
    print('BINOCULAR',len(high),int(known.sum()),int(np.count_nonzero(high)),flush=True)
    if (not np.array_equal(idx,j) or low.any() or not known.any() or not np.isfinite(high).all()
            or np.any(high[known]<=0) or np.any(high[~known]!=0)):
        raise ValueError('unresolved flash or dark background')
    return idx,high,mapper


def measure(a,graph,vision,gain):
    idx,high,mapper=optical(vision)
    sub={'R1-6':list(map(int,vision.body_ids))}
    sub.update({k:sorted(b for b,kind in a.kind.items() if kind==k) for k in ('L1','L2',*TARGETS)})
    all_ids=list(dict.fromkeys(b for v in sub.values() for b in v))
    lookup={b:i for i,b in enumerate(all_ids)}
    rows=np.array([a.lookup[b] for b in all_ids])
    point=LivePoint(graph,gain,rows)
    flash=round(FLASH_MS/DT_MS)
    chunk=round(RocketPlant().dt*1000/DT_MS)
    if flash*DT_MS!=FLASH_MS:raise ValueError('inexact flash timing')
    steps=INTERVALS*flash
    empty=np.empty(0,np.intp)
    drive=np.zeros((chunk,len(a.ids)))
    first=None
    while point.tick<steps:
        tick=point.tick
        end=min(steps,tick+chunk,flash if tick<flash else steps)
        drive[:,idx]=high if tick<flash else 0.
        point.advance(tick,drive[:end-tick],induction=0,observe_nodes=empty)
        if point.journal:
            t,b=point.journal[0]
            first=dict(tick=t,body=b,kind=a.kind[b],same_tick=sum(i==t for i,_ in point.journal))
            if t and b in lookup:
                first['voltage_before_reset']=float(REST+A*(point.volts[t-1][lookup[b]]-REST))
                if first['voltage_before_reset']<=THRESHOLD:
                    raise ArithmeticError('first spike inconsistent with empty preceding history')
            break
    end=steps if first is None else first['tick']
    print('UNRESET',end,'planned',steps,'first',first,flush=True)
    events,history=point.evidence()
    v=history[:end]-REST
    if not len(v) or not np.isfinite(v).all():raise ValueError('no finite quiet prefix')
    summary=dict(graph=GRAPH_ID,source='https://pmc.ncbi.nlm.nih.gov/articles/PMC4243710/',
        nodes=len(a.ids),pairs=len(a.weights),graded=graph.owned,
        circuit=point.identity,eye=mapper.identity,lit=int((high>0).sum()),illumination='relative only, dark to white',
        dt_ms=DT_MS,flash=flash,planned_ticks=steps,silent_ticks=end,first_event=first,
        induction=0,voltage_reference_mv=REST,groups={},biological_validation=False)
    arrays=dict(tick=np.arange(end),retina=np.asarray(vision.body_ids),drive_on=high,
                point_events=events[events[:,0]<=(end if first else end-1)],edges=np.array(graph.on_edges))
    destinations={y for _,y,_ in graph.on_edges}
    for kind,ids in sub.items():
        take=[lookup[b] for b in ids]
        data=v[:,take]
        mean=data.mean(1)
        light=mean[:flash]
        leave=mean[flash:]
        item=dict(bodies=len(ids),nonzero=int((data!=0.).any(0).sum()),
                  light_mean_min=float(light.min()),light_mean_max=float(light.max()),
                  end_light=float(light[-1]) if end>=flash else None,
                  recovery_mean_min=float(leave.min()) if len(leave) else None,
                  recovery_mean_max=float(leave.max()) if len(leave) else None)
        if kind in TARGETS:
            other=set()
            for src,dst,n,config in graph.operators[:-1]:
                other.update(set(map(int,a.ids[dst]))&set(ids))
            item.update(direct_targets=len(set(ids)&destinations),other_graded_inputs=len(other),
                        light_positive=int((data[:flash]>0).any(0).sum()),
                        recovery_negative=int((data[flash:]<0).any(0).sum()) if len(leave) else None)
        summary['groups'][kind]=item
        print('POLARITY',kind,item,flush=True)
        arrays[kind+'_bodies']=np.asarray(ids)
        arrays[kind+'_mean_mv']=mean
        arrays[kind+'_low_mv']=data.min(0)
        arrays[kind+'_high_mv']=data.max(0)
        arrays[kind+'_last_mv']=data[-1]
    if first:
        verdict='point_threshold_interrupted'
    elif any(s['other_graded_inputs'] for k,s in summary['groups'].items() if k in TARGETS):
        verdict='multiple_graded_routes'
    else:
        verdict='opposite_phase_present' if all(summary['groups'][k]['light_mean_max']>0 and
            summary['groups'][k]['recovery_mean_min']<0 for k in TARGETS) else 'missing_biphasic_response'
    summary['result']=verdict
    print('POLARITY_RESULT',verdict)
    return summary,arrays


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    graph=Topology(a,paths,vision,labels,on_path='direct')
    summary,arrays=measure(a,graph,vision,unit)
    summary.update(chemistry=lock,unknown_point_current=0)
    (out/'on_flash.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'on_flash.npz',**arrays)


if __name__=='__main__':run()
