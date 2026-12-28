"""Original graded visual owners and full point event loop after a short R pulse."""
from pathlib import Path
from time import perf_counter
import json
import math
import numpy as np

from .vertical_archives import fetch
from .vertical_channel import Boundary
from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry
from .pitch_response import assign
from .live_signed_point import Topology,LivePoint
from .live_thermal_bench import (DT_S,PARENT_S,BASE,AristaTonicProbe,PPL,
    MOTOR_BODIES,PitchBench,mechanical_control,source_body)
from .flight_vision import FlightVision
from .landing_event_trace import DN
from .relay_operating import traces
from .thermal_escape_replay import REST,DT_MS,DELAY

PARENT=('https://github.com/TryDotAtwo/mukha/releases/download/visual-columns-20261227/visual-columns.zip',
        'eee8e8b3a3048213e241291301d0068b24bffe530da88f05d57c03aa958096c5')


class AmbientBoundary(Boundary):
    identity='prescribed-R-pulse-with-only-ambient-VP2'
    def __init__(self,rows,allowed):
        super().__init__(rows)
        self.allowed=allowed

    def check(self,t,drive,light):
        if (t!=self.next or light.shape!=(len(drive),len(self.rows))
                or not np.array_equal(drive,np.broadcast_to(self.allowed,drive.shape))):
            raise ValueError('R history plus fixed peripheral drive only')


def prepare(folder):
    root=Path('resources')
    root.mkdir(exist_ok=True)
    fetch(PARENT,['continuous-photons/cockpit.'+ext for ext in ('json','npz')],folder)
    parent=json.loads((folder/'cockpit.json').read_text())
    if (parent['graph']!=GRAPH_ID or parent['graded_profile']!='bilateral'
            or parent['dt_ms']!=DT_MS or parent['induction'] or parent['spatial_apl']
            or tuple(parent['motor_ids'])!=MOTOR_BODIES or any(q['events'] for q in parent['arms'].values())):
        raise ValueError('different recorded input')
    with np.load(folder/'cockpit.npz',allow_pickle=False) as z:
        cells=z['body_ids'].tolist()
        ids=z['record_ids']
        where={int(b):i for i,b in enumerate(ids)}
        cols=np.array([where[b] for b in cells])
        if not np.array_equal(ids[cols],cells) or len(where)!=len(ids):
            raise ValueError('recorded voltage order')
        traces_by_arm={k:z[k+'_voltage'] for k in ('minus','plus')}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    view=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    graph=Topology(a,paths,view,labels,on_path='relay',l2_return_to=cells,
                   relay_offsets_mv={f:x[0]-REST for f,x in tr.items()},vertical='bilateral')
    if graph.owned!=parent['graded_pairs'] or lock['sha256']!=parent['chemistry']['sha256']:
        raise ValueError('wrong owner count or chemistry')
    return a,graph,parent,units,ids,cols,traces_by_arm


def difference(a,events,reference):
    # Both journals must be in canonical tick and graph order.
    # A positive sign is an event present in events only.
    left={tuple(map(int,x)) for x in events}
    right={tuple(map(int,x)) for x in reference}
    if len(left)!=len(events) or len(right)!=len(reference):raise ValueError('duplicate event')
    groups={}
    for t,b in sorted(left^right):
        label=a.kind[b] or '?'
        tags=['all']
        if label.startswith('DN'):tags.append('descending')
        if b in PPL:tags.append('PPL101')
        if b in MOTOR_BODIES:tags.append('motor')
        for k in tags:
            row=groups.setdefault(k,dict(first=[t,b,label,1 if (t,b) in left else -1],n=0))
            row['n']+=1
    return groups


def physical(a,arms,angles,n,arrays):
    xml=source_body(Path('resources'))
    result={}
    for name,angle in zip(('minus','plus'),angles,strict=True):
        cases={}
        def drive(pattern):
            key=tuple(map(tuple,pattern))
            if key not in cases:
                cases[key]=mechanical_control(a,xml,angle,pattern,n)
            return cases[key]
        live=drive(arms[name])
        baseline=drive(arms['blank'])
        silent=drive(np.empty((0,2),np.int64))
        for tag,(pose,craft) in zip(('recorded','background','motor_off'),(live,baseline,silent),strict=True):
            arrays[f'{name}_{tag}_pose']=pose
            arrays[f'{name}_{tag}_craft']=craft
        def delta(x,y):
            if not np.array_equal(x[1][:,0],y[1][:,0]):raise ValueError('vehicle clocks')
            err=np.degrees(abs(x[1][:,2])-abs(y[1][:,2]))
            return dict(peak_abs_stick_rad=float(abs(x[0][:,-2]-y[0][:,-2]).max()),
                   peak_abs_applied=float(abs(x[1][:,1]-y[1][:,1]).max()),
                   final_error_change_deg=float(err[-1]),mean_error_change_deg=float(err.mean()))
        result[name]=dict(start_deg=angle,distinct_schedules=len(cases),
            input_minus_background=delta(live,baseline),background_minus_motor_off=delta(baseline,silent))
        print('ACTUATION',name,json.dumps(result[name]),flush=True)
    return result


def run():
    start=perf_counter()
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    a,top,parent,unit,ids,cols,wave=prepare(Path('input'))
    recorded=np.array([a.lookup[int(b)] for b in ids])
    ri=recorded[cols]
    cue=AristaTonicProbe(a.ids,allocation='per_arista')
    index,value=cue.project(0,BASE,1)
    ambient=np.zeros(len(a.ids))
    ambient[index]=value
    if np.any(ambient[ri]) or not np.isfinite(value).all():raise ValueError('overlapping inputs')
    step=round(PitchBench.dt/DT_S)
    prefix=round(PARENT_S/DT_S)+max(round(1/(f*DT_S)) for f in cue.target_hz(BASE))
    n=2*(prefix//step)*step
    m=parent['ticks']
    if any(x.shape!=(m,len(ids)) for x in wave.values()) or m>=n:
        raise ValueError('wrong pulse duration')
    kind=np.array([a.kind[int(b)] or '' for b in a.ids])
    ids_to_record=np.flatnonzero(np.isin(kind,(*DN,'VS','DNp22','LPi34','LPi43','TRN_VP2'))|
                                 np.isin(a.ids,(*MOTOR_BODIES,*PPL)))
    motor_ix=np.array([a.lookup[x] for x in MOTOR_BODIES])
    arrays=dict(monitor=a.ids[ids_to_record],types=kind[ids_to_record],
                 thermal_ids=a.ids[index],thermal_increments_mv=value)
    summary=dict(graph=GRAPH_ID,parent=PARENT,graph_size=[len(a.ids),len(a.weights)],
        graded_pairs=top.owned,dt_ms=DT_MS,steps=n,optical_ticks=m,delay=DELAY,
        model='clamped R, no inferred signs for unclear cells, 25 C per arista VP2',
        spike_to_motor=list(MOTOR_BODIES),induction=False,spatial_apl=False,
        biological_acceptance=False,closed_loop=False,arms={})
    print('EXPOSURE',n,m,ambient[index],flush=True)
    arms={}
    def save():
        summary['elapsed_s']=perf_counter()-start
        (out/'ambient.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(out/'ambient.npz',**arrays)
    for name in ('minus','plus','blank'):
        before=perf_counter()
        rest=np.full((1,len(ri)),REST)
        pulse=np.ascontiguousarray(wave[name][:,cols]) if name in wave else None
        point=LivePoint(top,unit,ids_to_record,retina=AmbientBoundary(ri,ambient))
        summary['identity']=point.identity
        spike=np.zeros((n,len(motor_ix)),np.uint8)
        for t in range(n):
            light=pulse[t:t+1] if pulse is not None and t<m else rest
            try:
                result=point.advance(t,ambient[None,:],induction=0,observe_nodes=motor_ix,light=light)
            except ValueError as e:
                hits=ri[point.inbox[ri]!=0]
                summary['stopped']=dict(tick=t,reason=str(e),arm=name,
                    retinal_ids=a.ids[hits].tolist(),incoming=point.inbox[hits].tolist())
                print('INCOMPATIBLE',summary['stopped'],flush=True)
                arrays[name+'_partial']=np.asarray(point.journal,dtype=np.int64).reshape(-1,2)
                save()
                raise
            spike[t]=result['spikes'][0]
            if t<m:
                if point.journal:raise ValueError(('point event during prefix',point.journal[0]))
                if name in wave and not np.array_equal(point.v[recorded],wave[name][t]):
                    j=int(np.flatnonzero(point.v[recorded]!=wave[name][t])[0])
                    summary['stopped']=dict(tick=t,arm=name,body=int(ids[j]),reason='prefix mismatch',
                        expected=float(wave[name][t,j]),actual=float(point.v[recorded[j]]))
                    save()
                    raise ValueError(summary['stopped'])
        events,volts=point.evidence()
        motors=events[np.isin(events[:,1],MOTOR_BODIES)]
        if spike.sum()!=len(motors) or not all(spike[t,MOTOR_BODIES.index(b)] for t,b in motors):
            raise ArithmeticError('different observed motor events')
        arms[name]=motors
        arrays[name+'_events']=events
        arrays[name+'_volts']=volts
        row=summary['arms'][name]=dict(events=len(events),observed_seconds=perf_counter()-before,
              matched_prefix=m if pulse is not None else None,motor=motors.tolist(),
              first=events[0].tolist() if len(events) else None)
        print('AMBIENT',name,json.dumps(row),flush=True)
    contrasts=summary['contrasts']={}
    for name,ref in [('minus','blank'),('plus','blank'),('plus','minus')]:
        changes=difference(a,arrays[name+'_events'],arrays[ref+'_events'])
        v=arrays[name+'_volts']-arrays[ref+'_volts']
        if not np.isfinite(v).all():raise ValueError('nonfinite recorded voltage')
        effects={}
        for tag in ('VS','DNp22','DNb05','motor','PPL101'):
            col=(np.isin(arrays['monitor'],MOTOR_BODIES if tag=='motor' else PPL)
                  if tag in ('motor','PPL101') else arrays['types']==tag)
            if not col.any():continue
            trace=np.abs(v[:,col]).max(axis=1)
            q=np.flatnonzero(trace)
            effects[tag]=dict(peak_mV=float(trace.max()),first=int(q[0]) if len(q) else None,
                               peak_tick=int(trace.argmax()) if len(q) else None)
        contrasts[name+'-'+ref]=dict(events=changes,voltage=effects)
        print('CHANGE',name,ref,changes,effects,flush=True)
    save()
    summary['physical']=physical(a,arms,parent['angles_deg'],n,arrays)
    save()


if __name__=='__main__':run()
