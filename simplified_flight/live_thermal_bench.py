"""A short physical closed loop with explicit ocular and thermal channels.

Each host owns its brain. Recorded outputs are opened only for scoring.
"""
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco
import numpy as np

from .cockpit import DT_S
from .embodied import EmbodiedFlight
from .flight_reinforcement import AristaTonicProbe
from .flight_vision import FlightVision
from .live_signed_point import LivePoint,Topology
from .passive_pitch_contact_check import prepare_passive_pitch_start,SPRING_REFERENCES_RAD,_SilentPilot
from .pitch_bench import PitchBench
from .registered_gaze import source_body,MANIFEST
from .resident_ort_pilot import AdaptedFlightVision
from .resident_pilot import ResidentPilot,MOTOR_BODIES
from .retinal_vertical import GRAPH_ID,published
from .signed_heat_pulse import BASE,WARM,PARENT_S,PPL
from .thermal_event_clock import events
from .thermal_withdrawal import conditional,profile


class Project:
    def __init__(self,vision,reference,*,occluded=False):
        self.occluded=occluded
        self.mapper=AdaptedFlightVision(vision,reference,baseline_scope='shared upright physical rig')
        self.drives=[]

    def project(self,eyes):
        idx,r=self.mapper.project(eyes)
        if self.occluded:
            r=np.zeros_like(r)
        self.drives.append(r)
        return idx,r


def body(xml,tilt,*,throttle_damping='stock', throttle_axis='longitudinal'):
    return prepare_passive_pitch_start(xml,MANIFEST,tilt,spring_reference_rad=0.,throttle_damping=throttle_damping, throttle_axis=throttle_axis)


def build(a,vision,topology,unit,reference,xml,angle,arm,steps,monitor,*,occluded=False,transmission=None):
    # Only a rendered pair of eye images and the seven physical temperature
    # channels cross into this neural runtime. Contact force is recorded only.
    circuit=LivePoint(topology,unit,[a.lookup[b] for b in monitor],transmission=transmission)
    proj=Project(vision,reference,occluded=occluded)
    thermal=AristaTonicProbe(a.ids,allocation='per_arista')
    pilot=ResidentPilot(circuit,a.ids,proj,thermal=thermal)
    cabin=body(xml,angle)
    bench=PitchBench(math.radians(angle))
    sim=EmbodiedFlight(bench,cabin,pilot,(5.,3.))
    begin=round(PARENT_S/DT_S)
    if begin%sim.neural_ticks:
        raise ValueError('thermal switch inside vehicle step')
    bodies=[]
    vehicle=[]
    pictures=[]
    def observe(row):
        forces=[sum(v) for v in row.pitch_contact_normal_force_model_units]
        bodies.append((row.tick,*pilot.activation,row.right_knee_opening_rad,*forces,
                       row.stick_rad[1],row.controls.pitch))
    def capture(plant,cockpit,eyes):
        pictures.append(np.stack((eyes.left_rgb,eyes.right_rgb)))
    observe(cabin.observe())
    start=perf_counter()
    for _ in range(steps):
        temp=WARM if arm=='warm' and circuit.tick>=begin else BASE
        control=bodies[-1][-1]
        craft,last=sim.advance(temperature_c=temp,induction=False,observe_body_step=observe,capture=capture)
        if craft.applied[1]!=control or last.tick!=circuit.tick:
            raise ValueError('wrong physical command or clock')
        vehicle.append((craft.tick,craft.applied[1],bench.pitch_rad,bench.velocity))
    elapsed=perf_counter()-start
    ev,volts=circuit.evidence()
    if len(pictures)!=len(proj.drives):
        raise ValueError('pilot did not sample every exposure')
    arrays=dict(events=ev,voltage=volts,body=np.array(bodies),vehicle=np.array(vehicle),
                eyes=np.array(pictures),drive=np.array(proj.drives))
    return arrays,elapsed


def first_error(x,y):
    change=np.argwhere(x!=y)
    if not len(change):
        return None
    i,j=map(int,change[0])
    return dict(row=i,field_index=j,tick=float(x[i,0]),actual=float(x[i,j]),
                reference=float(y[i,j]),max_abs_by_column=abs(x-y).max(0).tolist())


def mechanical_control(a,xml,angle,motor,end):
    from .thermal_stick import Recorded,SilentProjection,trace
    recorded=Recorded(a,end)
    recorded.load(motor.tolist())
    pilot=ResidentPilot(recorded,a.ids,SilentProjection())
    rig=EmbodiedFlight(PitchBench(math.radians(angle)),body(xml,angle),pilot,(5.,3.))
    return trace(rig,end//rig.neural_ticks)


def score(folder,a,variant,arm,angle,xml,top,m,arrays):
    expected=json.loads((folder/'withdrawal.json').read_text())
    stick=json.loads((folder/'stick.json').read_text())
    if any(s['graph']!=GRAPH_ID or s['dt_s']!=DT_S for s in (expected,stick)):
        raise ValueError('wrong control')
    end=len(arrays['voltage'])
    with np.load(folder/'withdrawal.npz') as f:
        parent=events(f,variant,arm)
        parent=parent[parent[:,0]<end]
        key=variant+'_'+arm
        pv=np.vstack((f[key+'_voltage'],f[key+'_continued_voltage']))[:end-expected['start']]
        ids=f['readout_body']
    live=arrays['events']
    diff={tuple(map(int,r)) for r in parent}^{tuple(map(int,r)) for r in live}
    motor=live[np.isin(live[:,1],MOTOR_BODIES)]
    parent_motor=parent[np.isin(parent[:,1],MOTOR_BODIES)]
    first=min((t for t,b in diff),default=None)
    same=len(diff)==0
    # Until a different event, incoming non-graded point histories have
    # the same drive. Their full FP64 states must reproduce the parent.
    stop=end if first is None else min(first,end)
    begin=expected['start']
    graded=set(top.rows)
    outside=[int(b) for b in ids if int(b) in m and a.lookup[int(b)] not in graded]
    if stop>begin and outside:
        ref=pv[:stop-begin,[list(ids).index(b) for b in outside]]
        got=arrays['voltage'][begin:stop,[m.index(b) for b in outside]]
        if not np.array_equal(ref,got):
            j,h=map(int,np.argwhere(ref!=got)[0])
            raise ArithmeticError((j+begin,outside[h],ref[j,h],got[j,h]))
    source=variant+'_'+arm+'_continued'
    refs=[k for k,r in stick['traces'].items() if r['tilt_deg']==angle and source in r['arms']]
    if len(refs)!=1:
        raise ValueError((source,angle))
    with np.load(folder/'stick.npz') as z:
        old=z[refs[0]+'_body']
        vehicle=z[refs[0]+'_vehicle']
        if arrays['body'].shape!=old.shape or arrays['vehicle'].shape!=vehicle.shape:
            raise ValueError('wrong physical interval')
        delta=arrays['body']-old
        effect=arrays['vehicle']-vehicle
    cross=dict(body=first_error(arrays['body'],old),vehicle=first_error(arrays['vehicle'],vehicle))
    control='archived'
    print('CROSS_MACHINE',angle,json.dumps(cross,allow_nan=False),flush=True)
    if any(cross.values()) or os.environ.get('EXPERIMENT')=='mechanical_review':
        # A same-host control separates a numerical/platform difference
        # from an actual effect of different commands. Retain both traces.
        measured,bench=mechanical_control(a,xml,angle,parent_motor,end)
        control='new same-host control'
        arrays['control_body']=measured
        arrays['control_vehicle']=bench
        delta=arrays['body']-measured
        effect=arrays['vehicle']-bench
        print('MATCHED_MACHINE',angle,first_error(arrays['body'],measured),
              first_error(arrays['vehicle'],bench),flush=True)
        if np.array_equal(motor,parent_motor) and (np.any(delta) or np.any(effect)):
            raise ArithmeticError('identical commands differ on the matched host')
    return dict(tilt=angle,cross_machine=cross,control=control,spikes=len(live),motor=motor.tolist(),teacher=live[np.isin(live[:,1],PPL)].tolist(),
                control_spikes=len(parent),equal_events=same,first_difference=first,
                different_body=[] if same else sorted(b for t,b in diff if t==first),
                checked_point_voltages=len(outside)*max(0,stop-begin),
                n_exposures=len(arrays['drive']),changed_input=int(np.any(arrays['drive']!=0,axis=0).sum()),
                absolute_max_drive_mv=float(abs(arrays['drive']).max()),
                peak_knee_rad=float(abs(delta[:,3]).max()),peak_control=float(abs(delta[:,-1]).max()),
                peak_applied_delta=float(abs(effect[:,1]).max()),
                angle_delta_deg=math.degrees(effect[-1,2]),end_tilt_deg=math.degrees(arrays['vehicle'][-1,2]),
                end_velocity=float(arrays['vehicle'][-1,3]))


def run(root,folder,out,condition):
    arm,variant=condition.split('-',1)
    if arm not in ('warm','sham'):
        raise ValueError(arm)
    cpu=next((l.split(':',1)[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
              if l.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else 'unknown'
    print('HOST',cpu,'mujoco',mujoco.__version__,'numpy',np.__version__,flush=True)
    a,_,paths,_=published(root)
    spec,original,labels,lock=conditional(folder,a,root)
    unit=profile(spec,labels,variant)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    xml=source_body(root)
    # Initialization renders a real common upright exposure only.
    upright=EmbodiedFlight(PitchBench(0.),body(xml,0),_SilentPilot(),(5.,3.))
    reference=upright.eyes
    top=Topology(a,paths,vision,original)
    cues=AristaTonicProbe(a.ids,allocation='per_arista')
    total=round(PARENT_S/DT_S)+max(round(1/(f*DT_S)) for f in cues.target_hz(BASE))
    steps=total//round(PitchBench.dt/DT_S)
    selected=set(top.vs+top.dn+top.vpn)|set(MOTOR_BODIES)|set(PPL)
    selected.update(b for b,k in a.kind.items() if k in ('DNp07','DNp10','DNb05','TRN_VP2'))
    monitor=sorted(selected)
    summary=dict(graph=GRAPH_ID,cpu=cpu,condition=condition,dt_s=DT_S,mujoco=mujoco.__version__,
                 profile=spec,graded_pairs=top.owned,vehicle_steps=steps,induction=False,
                 eyes=vision.metadata(),neutral_preparation='zero spring offset and pitch',
                 episodes={},scope='conditional mixed point and graded, no training, short pitch bench')
    arrays=dict(monitor=np.array(monitor),retina=vision.body_ids,
                reference=np.stack([reference.left_rgb,reference.right_rgb]))
    for angle in sorted(SPRING_REFERENCES_RAD):
        rows,elapsed=build(a,vision,top,unit,reference,xml,angle,arm,steps,monitor)
        try:
            result=score(folder,a,variant,arm,angle,xml,top,monitor,rows)
        except Exception:
            out.mkdir(exist_ok=True)
            np.savez_compressed(out/'comparison_error.npz',**rows)
            raise
        result['seconds']=elapsed
        summary['episodes'][angle]=result
        print('LIVE_EPISODE',condition,angle,json.dumps({k:v for k,v in result.items() if k!='teacher'}),flush=True)
        for k,x in rows.items():
            arrays[str(angle)+'_'+k]=x
    lo,hi=sorted(SPRING_REFERENCES_RAD)
    def change(k):
        return abs(arrays[str(lo)+'_'+k]-arrays[str(hi)+'_'+k])
    summary['opposing_drive_linf_mv']=float(change('drive').max())
    if not summary['opposing_drive_linf_mv']>0:
        raise ValueError('optical controls do not differ')
    dv=change('voltage')
    summary['difference_by_type_mv']={k:float(dv[:,[j for j,b in enumerate(monitor) if a.kind[b]==k]].max())
                                       for k in sorted({a.kind[b] for b in monitor})}
    print('LIVE_VISION',condition,summary['opposing_drive_linf_mv'],summary['difference_by_type_mv'],flush=True)
    out.mkdir(exist_ok=True)
    (out/'live.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'live.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'),os.environ['BACKGROUND'])
