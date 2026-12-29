"""A resumable full-anatomy physical pitch session."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .flight_reinforcement import AristaTonicProbe
from .flight_vision import FlightVision
from .live_signed_point import LivePoint,Topology,REFRACTORY
from .live_thermal_bench import (Project,body,source_body,EmbodiedFlight,PitchBench,
                                 _SilentPilot,ResidentPilot,MOTOR_BODIES)
from .pitch_response import assign
from .pitch_snapshot import read,save
from .registered_gaze import XML
from .resident_pilot import SPIKE_ACTIVATION,MUSCLE_DECAY
from .foreleg_readout import ForelegDecoder,ForelegPilot,inventory
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .registered_gaze import MANIFEST
from .retinal_vertical import GRAPH_ID,published,staged
from .signed_heat_pulse import BASE,WARM,PARENT_S,DT_S,PPL
from .thermal_withdrawal import conditional
from .vertical_archives import fetch,CLOCK,LABELS


def resolve_transfer(drive,observations):
    if drive=='archived_torque':
        if observations:
            raise ValueError('historical diagnostic cannot use calibration data')
        return None
    # Reject an unsupported point model before opening the full graph.
    return ForelegDecoder(inventory(),'nerve',drive=drive,observations=observations)


def setup(root,condition,tilt,*,reuse,occluded,ground=False,disconnect_left=False,
          throttle_damping='stock',display_start=None,throttle_axis='longitudinal',apl_map=None,on_path='point',
          motor_transfer='archived_torque',observations=(),throttle_balance='single'):
    decoder=resolve_transfer(motor_transfer,observations)
    if ground and decoder is not None:
        raise ValueError('ground diagnostics require the archived bilateral wiring')
    if (ground and tilt!=0.) or (disconnect_left and not ground):
        raise ValueError('incompatible foreleg and launch setup')
    root.mkdir(exist_ok=True,parents=True)
    if reuse:
        a,_,paths,_=staged(root)
        xml=root/'flymimic/assets/models'/XML
    else:
        a,_,paths,_=published(root)
        xml=source_body(root)
    # Bind the original chemistry archive on load, independently of the snapshot.
    fetch(CLOCK,LABELS,root)
    spec,original,labels,lock=conditional(root,a,root)
    arm,variant=condition.split('-',1)
    if arm not in ('sham','warm'): raise ValueError('unknown temperature')
    unit,_=assign(a,root,spec,labels,lock,variant)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    display={} if display_start is None else dict(front_altimeter=True,wide_altimeter=True,
                indexed_altimeter=True,altimeter_start_s=display_start)
    def cabin(angle):
        muscles = {} if decoder is None else dict(right_knee_model='mirrored_muscles',muscle_step='held')
        return prepare_passive_pitch_start(xml,MANIFEST,angle,spring_reference_rad=0.,
              throttle_balance=throttle_balance,throttle_damping=throttle_damping,
              throttle_axis=throttle_axis,**muscles)
    reference=EmbodiedFlight(PitchBench(0.),cabin(0),_SilentPilot(),(5.,3.),**display).eyes
    mapper=Project(vision,reference,occluded=occluded)
    top=Topology(a,paths,vision,original,apl_map=apl_map,on_path=on_path)
    effectors=MOTOR_BODIES if decoder is None else decoder.bodies
    monitors=sorted(set(top.vpn)|set(effectors)|set(PPL))
    circuit=LivePoint(top,unit,[a.lookup[b] for b in monitors])
    bridge=AristaTonicProbe(a.ids,allocation='per_arista')
    if ground:
        from .plant import RocketPlant
        from .bilateral_tibia import TibialPilot
        pilot=TibialPilot(circuit,a.ids,mapper,thermal=bridge,disconnect_left=disconnect_left)
        plant=RocketPlant()
    else:
        pilot=(ResidentPilot(circuit,a.ids,mapper,thermal=bridge) if decoder is None else
               ForelegPilot(circuit,a.ids,mapper,thermal=bridge,scope='nerve',
                            drive=motor_transfer,observations=observations))
        plant=PitchBench(math.radians(tilt))
    sim=EmbodiedFlight(plant,cabin(tilt),pilot,(5.,3.),**display)
    context=dict(graph=GRAPH_ID,condition=condition,tilt_deg=tilt,occluded=occluded,
        circuit=circuit.identity,vision=mapper.mapper.identity,mode='induction-off',
        point_refractory_ticks=REFRACTORY,point_refractory_exceptions=[],
        physiology_validated=False,
        preparation='passive neutral spring',receptors='per_arista',dt_s=DT_S,
        heating=[PARENT_S,BASE,WARM],actuators=list(MOTOR_BODIES),
        muscle=[MUSCLE_DECAY,SPIKE_ACTIVATION],plant=sim.plant.snapshot()['schema'],
        vehicle_dt_s=sim.plant.dt,eye_ticks=sim.eye_ticks)
    if decoder is not None:
        context.update(actuators=list(decoder.bodies),muscle=json.loads(json.dumps(decoder.binding)),
                       motor_transfer=motor_transfer,preparation='held mirrored muscles',
                       scope='nerve-concordant candidates only, conditional excitation support',
                       unresolved=[b for b in decoder.bodies if b not in decoder.channels])
    if ground:
        context.update(actuators=[list(g) for g in pilot.groups],disconnect_left=disconnect_left,
                       twitch='per emitted motor spike',initial='ground',plant_model=plant.snapshot()['model'])
    if throttle_balance!='single':context['throttle_balance']=throttle_balance
    if throttle_damping!='stock':context['throttle_damping']=throttle_damping
    if throttle_axis!='longitudinal':context['throttle_axis']=throttle_axis
    if on_path!='point':context['on_path']=on_path
    if circuit.feedback is not None:
        from .apl_feedback import CONFIG
        context.update(apl=list(CONFIG),apl_direct_500ms_supported=False)
    context.update(display)
    return sim,context,monitors


def restore(sim,context,path):
    state=read(path,context,mapper=sim.pilot.projector.mapper)
    t=state.pilot.circuit.tick
    if (t!=state.body.tick or t!=state.pilot.tick or state.neural_start_tick!=0
            or state.eyes.tick!=max(0,(t-1)//sim.eye_ticks*sim.eye_ticks)):
        raise ValueError('inconsistent saved session clocks')
    # A saved held image can affect decisions before the next exposure.
    sim.pilot.projector.mapper.project(state.eyes)
    sim.restore(state)


def segment(sim,arm,stop,monitor,path):
    c=sim.pilot.circuit
    start=c.tick
    if not start<stop or (stop-start)%sim.neural_ticks:
        raise ValueError('end tick must follow the start at a vehicle boundary')
    first_event,first_v=len(c.journal),len(c.volts)
    thermal_tick=round(PARENT_S/DT_S)
    if thermal_tick%sim.neural_ticks: raise ValueError('heat onset inside a vehicle step')
    positions=[]
    vehicles=[]
    views=[]
    exposed=[]
    def pose(s):
        forces=[sum(f) for f in s.pitch_contact_normal_force_model_units]
        positions.append((s.tick,*sim.pilot.activation,s.right_knee_opening_rad,*forces,
                          s.stick_rad[1],s.controls.pitch))
    def capture(plant,cabin,eyes):
        exposed.append(eyes.tick)
        views.append(np.stack((eyes.left_rgb,eyes.right_rgb)))
    pose(sim.cockpit.observe())
    began=perf_counter()
    while c.tick<stop:
        drive=WARM if arm=='warm' and c.tick>=thermal_tick else BASE
        held=positions[-1][-1]
        vehicle,last=sim.advance(induction=False,temperature_c=drive,observe_body_step=pose,capture=capture)
        if vehicle.applied[1]!=held or last.tick!=c.tick:
            raise ArithmeticError('unmeasured command or incorrect time')
        vehicles.append((vehicle.tick,vehicle.applied[1],sim.plant.pitch_rad,sim.plant.velocity))
    elapsed=perf_counter()-began
    events=np.array(c.journal[first_event:],np.int64).reshape(-1,2)
    voltage=np.array(c.volts[first_v:])
    if not np.isfinite(voltage).all(): raise ArithmeticError('invalid readout')
    motors=events[np.isin(events[:,1],getattr(getattr(sim.pilot,"decoder",None),"bodies",MOTOR_BODIES))]
    print('SEGMENT',start,stop,len(events),motors.tolist(),max(abs(v[1]) for v in vehicles),
          'seconds',elapsed,flush=True)
    np.savez_compressed(path,events=events,monitor=monitor,volts=voltage,body=np.array(positions),
                        vehicle=np.array(vehicles),views=np.array(views),frames=np.array(exposed))
    return dict(first=start,end=stop,spikes=len(events),motor=motors.tolist(),seconds=elapsed,
                peak_applied=max(abs(v[1]) for v in vehicles),pitch_final_rad=sim.plant.pitch_rad)


def run(args):
    if (getattr(args,'exposure_plan',None) is not None or getattr(args,'fork_sham',False)
            or args.condition.startswith('scheduled-')) and args.vision!='molecular':
        raise ValueError('a finite exposure requires the molecular pitch command')
    if getattr(args,'t1_passive','source')!='source' and args.vision!='molecular':
        raise ValueError('use the held molecular cockpit for the passive T1 sensitivity')
    if getattr(args,'probe_gamma1_mark',None) is not None and args.vision!='molecular':
        raise ValueError('a local mark probe requires molecular vision')
    if getattr(args,'induction_until',None) is not None and getattr(args,'artificial_gamma1',None)!='induction':
        raise ValueError('supply --artificial-gamma1 induction for an induction window')
    if args.vision=='molecular':
        if args.on_path is None:
            args.on_path='relay'
        from .molecular_session import run as run_molecular
        return run_molecular(args)
    if getattr(args,'artificial_gamma1',None) is not None:
        raise ValueError('the local gamma1 profile requires molecular vision')
    if getattr(args,'retinal_current',None) is not None:
        raise ValueError('point-to-photoreceptor conversion requires molecular eyes')
    if args.knee_input or args.receptor_trace or args.retinal_execution!='auto':
        raise ValueError('the supplied observation options require molecular vision')
    if args.on_path is None:
        args.on_path='point'
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    sim,context,monitor=setup(args.inputs,args.condition,args.tilt,reuse=args.reuse,occluded=args.occluded,apl_map=args.apl_map,on_path=args.on_path,
           throttle_balance=getattr(args,'throttle_balance','single'),motor_transfer=args.motor_transfer,
           observations=json.loads(args.excitation.read_text()) if args.excitation else ())
    if args.restore:
        restore(sim,context,args.restore)
    arm=args.condition.split('-',1)[0]
    c=sim.pilot.circuit
    info=dict(context=context,start_tick=c.tick)
    if isinstance(sim.pilot,ForelegPilot):
        info['motor_projection']=sim.pilot.decoder.coverage
    c.plan_delivery(args.end,folder=args.inputs)
    if args.cut is not None:
        if not c.tick<args.cut<args.end: raise ValueError('cut outside session')
        info['prefix']=segment(sim,arm,args.cut,monitor,out/'prefix.npz')
        cp=sim.checkpoint()
        save(out/'checkpoint.npz',context,cp,mapper=sim.pilot.projector.mapper)
        q=cp.pilot.circuit
        info['cut']=dict(tick=q.tick,eye_tick=cp.eyes.tick,pending=sum(map(len,q.pending)),
                         operators=len(q.graded),varying_histories=sum(
                           int(np.any(g.history!=g.history[0])) for g in q.graded))
        print('SPLIT',info['cut'],flush=True)
    info['segment']=segment(sim,arm,args.end,monitor,out/'trace.npz')
    save(out/'end.npz',context,sim.checkpoint(),mapper=sim.pilot.projector.mapper)
    info['delivery']=c.delivery.report()
    (out/'session.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',required=True)
    p.add_argument('--tilt',required=True,type=float)
    p.add_argument('--inputs',required=True,type=Path)
    p.add_argument('--reuse',action='store_true',help='open inputs staged by the first invocation')
    p.add_argument('--occluded',action='store_true')
    p.add_argument('--restore',type=Path)
    p.add_argument('--apl-map',type=Path,help='Use verified APL projection for fast local inhibition only')
    p.add_argument('--throttle-balance',choices=('single','opposed'),default='single',
                   help='Original translating mass or ideal opposing racks with unchanged total inertia')
    p.add_argument('--vision',choices=('point','molecular'),default='point')
    p.add_argument('--artificial-gamma1',choices=('inference','induction'),
                   help='Experimental local release law. Both modes retain passive dynamics and queued releases.')
    p.add_argument('--t1-passive',choices=('source','published-median','published-continuous'),default='source',
                   help='Right T1 law. published-median retains the old mount. published-continuous also uses the spring before assembly.')
    p.add_argument('--probe-gamma1-mark',choices=('keep','erase'),
                   help='One readout intervention after restore. Keep all pending releases, resource and other state.')
    p.add_argument('--exposure-plan',type=Path,
                   help='Finite physical input and induction window for scheduled-* conditions')
    p.add_argument('--fork-sham',action='store_true',
                   help='Start this exposure on an unmodified sham snapshot exactly at its first tick')
    p.add_argument('--induction-until',type=int,
                   help='Exclusive absolute tick at a vehicle boundary. The induction switch is independent of saving.')
    p.add_argument('--knee-input',type=Path,help='Explicit diagnostic RightKneeInput, uncalibrated')
    p.add_argument('--retinal-execution',choices=('reference','batch','auto'),default='auto',
                   help='Numerical executor only. The snapshot is portable between executors.')
    p.add_argument('--retinal-current',choices=('slope',),
                   help='Conditional signed current preserving the point model dV/dt. Default rejects unmapped inputs.')
    p.add_argument('--receptor-trace',action='store_true',help='Save dense receptor traces by exposure')
    p.add_argument('--on-path',choices=('point','direct','relay'),
                   help='L1 to Mi1/Tm3. Relay also uses nonspiking cholinergic outputs. Uncalibrated')
    p.add_argument('--motor-transfer',required=True,choices=('archived_torque','lower','upper','identified'),
                   help='Explicit diagnostic drive or a conditional excitation model')
    p.add_argument('--excitation',type=Path,help='Independent matched excitation intervals')
    p.add_argument('--cut',type=int)
    p.add_argument('--end',required=True,type=int)
    p.add_argument('--output',required=True,type=Path)
    run(p.parse_args())
