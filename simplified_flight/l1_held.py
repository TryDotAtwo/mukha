"""Continue an existing binocular flash with the light left ON.

Read the accepted offset branch instead of running it twice. Time zero
for both arms is the instant of intervention on the cameras.
"""
from pathlib import Path
import json
import numpy as np

from .flight_vision import FlightVision
from .l1_flash import optical, TARGETS
from .live_signed_point import Topology, LivePoint, PointState
from .pitch_response import assign
from .pitch_snapshot import read
from .plant import RocketPlant
from .point_frontier import chemistry
from .retinal_vertical import GRAPH_ID,published
from .thermal_escape_replay import REST,DT_MS,DELAY


def first(mask):
    loc=np.flatnonzero(mask)
    return int(loc[0]) if len(loc) else None


def contrast(off,held):
    if off.shape!=held.shape or not (np.isfinite(off).all() and np.isfinite(held).all()):
        raise ValueError('mismatched recovery intervals')
    j=int(off.argmin())
    delta=off-held
    return dict(off_first_below=first(off<0),held_first_below=first(held<0),
        off_min=float(off[j]),off_min_tick=j,held_at_off_min=float(held[j]),
        held_min=float(held.min()),held_min_tick=int(held.argmin()),delta_at_off_min=float(delta[j]),
        delta_min=float(delta.min()),delta_max=float(delta.max()),mean_delta=float(delta.mean()),
        off_tail=float(off[-1]),held_tail=float(held[-1]),
        negative_time_ms=[int((z<0).sum())*DT_MS for z in (off,held)],
        negative_excursions=[int(((z[1:]<0)&(z[:-1]>=0)).sum())+int(z[0]<0) for z in (off,held)])


def run():
    root,out,parent=map(Path,('resources','vertical','parent'))
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    origin=json.loads((parent/'on_flash.json').read_text())
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    idx,high,mapper=optical(vision)
    graph=Topology(a,paths,vision,labels,on_path='relay')
    flash=origin['flash']
    kinds=['R1-6','L1','L2',*TARGETS,'T4']
    with np.load(parent/'on_flash.npz',allow_pickle=False) as z:
        cells={k:z[k+'_bodies'] for k in kinds}
        dark={k:z[k+'_mean_mv'][flash:] for k in kinds}
        record=z['point_events']
        record=record[record[:,0]>=flash]
        exposure=z['drive_on']
        if (not np.array_equal(z['retina'],vision.body_ids) or exposure.dtype!=high.dtype
            or not np.array_equal(high>0,exposure>0)):
            raise ValueError('changed registered projection')
        delta=float(abs(exposure-high).max())
        print('OPTICAL_REPROJECTION_MV',delta,int(np.count_nonzero(high!=exposure)),flush=True)
        np.testing.assert_allclose(exposure,high,atol=1e-8,rtol=1e-10)
        # Reuse the exact illumination presented before the branch.
        high=exposure
    bs=np.concatenate(list(cells.values()))
    rows=np.array([a.lookup[int(b)] for b in bs])
    c=LivePoint(graph,unit,rows)
    context=dict(circuit=c.identity,vision=mapper.identity,graph=GRAPH_ID,flash=flash,
                 induction=0,source='dark-white-registered')
    if (origin['offset_context']!=context or origin['chemistry']!=lock
        or len(np.unique(bs))!=len(bs)):raise ValueError('wrong branch')
    saved=read(parent/'offset.npz',context,state_type=PointState)
    c.restore(saved)
    if c.tick!=flash:raise ValueError('wrong saved tick')
    chunk=round(RocketPlant().dt*1000/DT_MS)
    drive=np.zeros((chunk,len(a.ids)))
    drive[:,idx]=high
    while c.tick<origin['planned_ticks']:
        c.advance(c.tick,drive[:origin['planned_ticks']-c.tick],induction=0,observe_nodes=np.empty(0,np.intp))
    events,trace=c.evidence()
    # If the host math differs, both arms need the same backend. Only
    # recompute the stored recovery segment, never the light prelude.
    first_cols=np.cumsum([0]+[len(group) for group in cells.values()])
    def average(history,i):
        return (history[:,list(range(first_cols[i],first_cols[i+1]))]-REST).mean(1)
    repeated=bool(delta or any(not np.array_equal(
        average(trace[:2*DELAY+1],kinds.index(k)),dark[k][:2*DELAY+1]) for k in TARGETS))
    if repeated:
        twin=LivePoint(graph,unit,rows)
        twin.restore(saved)
        drive.fill(0.)
        while twin.tick<origin['planned_ticks']:
            twin.advance(twin.tick,drive[:origin['planned_ticks']-twin.tick],induction=0,
                         observe_nodes=np.empty(0,np.intp))
        other,original=twin.evidence()
        new={k:average(original,i) for i,k in enumerate(kinds)}
        drift={k:float(abs(new[k]-dark[k]).max()) for k in kinds}
        print('SAME_HOST_DARK',np.array_equal(other,record),drift,flush=True)
        record,dark=other,new
    else:
        drift=None
    diff=set(map(tuple,events.tolist()))^set(map(tuple,record.tolist()))
    first_diff=None if not diff else min(diff)
    report=dict(graph=GRAPH_ID,parent=origin['offset_context'],dt_ms=DT_MS,first_point_difference=first_diff,
                reprojected_difference_mv=delta,matched_host_replay=drift,off_spikes=len(record),held_spikes=len(events),difference=len(diff),groups={},physiology=False)
    print('HELD_POINT',first_diff,len(record),len(events),len(diff),flush=True)
    # Same order and reduction as in the saved branch.
    data=dict(events=events,dark_events=record)
    start=0
    v=trace-REST
    for k,group in cells.items():
        stop=start+len(group)
        observed=v[:,list(range(start,stop))].mean(1)
        stats=contrast(dark[k],observed)
        report['groups'][k]=stats
        data[k+'_mean_mv']=observed
        data[k+'_dark_mv']=dark[k]
        data[k+'_off_minus_held_mv']=dark[k]-observed
        print('HELD_CURVE',k,stats,flush=True)
        if k in TARGETS:
            latency=2*DELAY+1
            if not np.array_equal(observed[:latency],dark[k][:latency]):
                raise ArithmeticError(('effect before direct path delay',k))
        start=stop
    report['polarity_specific_to_offset']=all(report['groups'][k]['off_min']<0<=
                         report['groups'][k]['held_min'] for k in TARGETS)
    print('SPECIFIC',report['polarity_specific_to_offset'])
    np.savez_compressed(out/'held.npz',**data)
    (out/'held.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
