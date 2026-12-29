"""Free six-DOF lunar vehicle with bilateral thoracic output.

This physical interface is an explicit model hypothesis. No program writes a
throttle or a gimbal value. There is no induction in this session.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .pitch_session import setup,restore,BASE,WARM,PARENT_S,DT_S
from .pitch_snapshot import save
from .plant import DRY_MASS,GRAVITY


BODY=('tick','ext_r','flex_r','ext_l','flex_l','q_l','opening_r','throttle_mm','pitch_rad',
      'n_throttle','n_forward','n_back','throttle','pitch','yaw','roll')
CRAFT=('tick','throttle','pitch','yaw','roll','x','y','z','qw','qx','qy','qz','vx','vy','vz',
       'wx','wy','wz','fuel','thrust','support_mask','strike','clearance')


def segment(sim,arm,end,path,*,on_step=None):
    c=sim.pilot.circuit
    start=c.tick
    if end<=start or (end-start)%sim.neural_ticks:
        raise ValueError('absolute end must advance whole vehicle steps')
    onset=round(PARENT_S/DT_S)
    if onset%sim.neural_ticks:raise ValueError('temperature starts during a held step')
    events_start=len(c.journal)
    plant=[]
    frames=[]
    eyes=[]
    poses=[]
    commands=[]
    def pose(x):
        a=x.controls
        contact={r.name:r.count for r in x.step_contacts}
        pads=[contact.get(name,0) for name in ('foreleg_throttle_contact','foreleg_stick_contact',
                                               'foreleg_stick_back_contact')]
        poses.append((x.tick,*sim.pilot.activation,sim.pilot.left_extensor_activation,
                      sim.pilot.left_flexor,x.left_knee_rad,x.right_knee_opening_rad,x.throttle_mm,
                      x.stick_rad[1],*pads,a.throttle,a.pitch,a.yaw,a.roll))
    def view(plant,cabin,frame):
        frames.append(frame.tick)
        eyes.append(np.stack((frame.left_rgb,frame.right_rgb)))
    def vehicle(x):
        plant.append((x.tick,*x.applied,*x.position,*x.quaternion,*x.velocity,*x.angular_velocity,
                      x.fuel,x.thrust,x.support_mask,x.hull_contact,x.foot_clearance))
    began=perf_counter()
    vehicle(sim.plant.state())
    pose(sim.cockpit.observe())
    while c.tick<end:
        temp=WARM if arm=='warm' and c.tick>=onset else BASE
        held=poses[-1][-4:]
        v,b=sim.advance(induction=False,temperature_c=temp,observe_body_step=pose,capture=view)
        if v.applied!=held or b.tick!=c.tick:raise ArithmeticError('unmeasured control or clock')
        vehicle(v)
        if on_step is not None: on_step(v)
        commands.append(temp)
    duration=perf_counter()-began
    p=np.array(poses)
    a=np.array(plant)
    if (len(p)!=end-start+1 or p.shape[1]!=len(BODY) or a.shape[1]!=len(CRAFT)
            or not np.isfinite(a).all() or not np.isfinite(p).all()):
        raise ArithmeticError('physical observation missing')
    ev=np.array(c.journal[events_start:],np.int64).reshape(-1,2)
    groups=sim.pilot.groups
    mot=ev[np.isin(ev[:,1],sum(groups,()))]
    np.savez_compressed(path,events=ev,body=p,vehicle=a,eyes=np.asarray(eyes),frames=np.array(frames,np.int64),
                        temperature_c=np.array(commands))
    flight=a[1:]
    weight=(DRY_MASS+flight[:,CRAFT.index('fuel')])*GRAVITY
    free=(flight[:,CRAFT.index('support_mask')]==0)&(flight[:,CRAFT.index('strike')]==0)
    up=free&(flight[:,CRAFT.index('vz')]>0)&(flight[:,CRAFT.index('clearance')]>0)
    result=dict(start=start,end=end,seconds=duration,motor=mot.tolist(),events=len(ev),
        motor_counts=[int(np.isin(mot[:,1],g).sum()) for g in groups],
        activation=np.max(p[:,1:5],axis=0).tolist(),throttle_contact_steps=int(np.count_nonzero(p[1:,9])),
        q_l_range=[float(p[:,5].min()),float(p[:,5].max())],
        slider_mm=[float(p[:,7].min()),float(p[:,7].max())],
        throttle=float(np.max(flight[:,1])),pitch=float(np.max(abs(flight[:,2]))),
        thrust_N=float(np.max(flight[:,CRAFT.index('thrust')])),
        thrust_to_weight=float(np.max(flight[:,CRAFT.index('thrust')]/weight)),
        rise_m=float(np.max(a[:,CRAFT.index('z')])-a[0,CRAFT.index('z')]),
        clearance_m=float(np.max(flight[:,CRAFT.index('clearance')])),
        free_ascending_steps=int(up.sum()),airborne_steps=int(free.sum()))
    print('FLIGHT',arm,{k:v for k,v in result.items() if k!='motor'},flush=True)
    return result


def run(args):
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    sim,context,_=setup(args.inputs,args.condition,0.,reuse=args.reuse,occluded=args.occluded,
                        ground=True,disconnect_left=args.disconnect_left,
                        throttle_balance=getattr(args,'throttle_balance','single'),
                        throttle_damping=args.throttle_damping,display_start=args.display_start,
                        throttle_axis=args.throttle_axis,apl_map=args.apl_map,on_path=args.on_path)
    if args.no_antenna_drive:
        if args.condition.split('-',1)[0]!='sham':
            raise ValueError('no temperature stimulus when terminal drive is disconnected')
        sim.pilot.thermal=None
        context['receptors']='no external VP2 current'
    if args.restore: restore(sim,context,args.restore)
    arm=args.condition.split('-',1)[0]
    c=sim.pilot.circuit
    log=dict(context=context,body_fields=BODY,vehicle_fields=CRAFT)
    if args.cut is not None:
        if not c.tick<args.cut<args.end:raise ValueError('cut must be inside segment')
        log['prefix']=segment(sim,arm,args.cut,out/'prefix.npz')
        save(out/'checkpoint.npz',context,sim.checkpoint(),mapper=sim.pilot.projector.mapper)
    log['segment']=segment(sim,arm,args.end,out/'trace.npz')
    save(out/'end.npz',context,sim.checkpoint(),mapper=sim.pilot.projector.mapper)
    (out/'session.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n')


def contrast(paths):
    info=[json.loads((d/'session.json').read_text()) for d in paths]
    active,off=[dict(x['context']) for x in info]
    if active.pop('disconnect_left') or not off.pop('disconnect_left') or active!=off:
        raise ValueError('different controls')
    with np.load(paths[0]/'trace.npz') as a,np.load(paths[1]/'trace.npz') as b:
        left=sum(active['actuators'][2:],[])
        ev=a['events']
        first=ev[np.isin(ev[:,1],left)]
        onset=int(first[0,0]) if len(first) else None
        before=len(a['body']) if onset is None else onset+1
        if not np.array_equal(a['body'][:before],b['body'][:before]):
            raise ArithmeticError('mechanical difference before efference')
        if not np.array_equal(a['temperature_c'],b['temperature_c']):
            raise ValueError('different stimulation')
        delta=a['vehicle']-b['vehicle']
        result=dict(first_left_emission=onset,
            peak_abs_throttle_difference=float(np.max(abs(delta[:,1]))),
            peak_abs_thrust_difference_N=float(np.max(abs(delta[:,CRAFT.index('thrust')]))),
            peak_abs_altitude_difference_m=float(np.max(abs(delta[:,CRAFT.index('z')]))),
            left_knee_difference_rad=float(np.max(abs(a['body'][:,5]-b['body'][:,5]))))
        print('LEFT_EFFECT',result,flush=True)
        Path('effect.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['compare']:
        contrast(list(map(Path,sys.argv[2:])))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('--inputs',required=True,type=Path)
        p.add_argument('--reuse',action='store_true')
        p.add_argument('--condition',required=True)
        p.add_argument('--occluded',action='store_true')
        p.add_argument('--disconnect-left',action='store_true')
        p.add_argument('--no-antenna-drive',action='store_true')
        p.add_argument('--throttle-balance',choices=('single','opposed'),default='single',
                       help='Original translating mass or ideal opposing racks with unchanged total inertia')
        p.add_argument('--throttle-damping',choices=('stock','critical'),default='stock')
        p.add_argument('--throttle-axis',choices=('longitudinal','tangent','acceleration','level','grip'),default='longitudinal')
        p.add_argument('--display-start',type=float,help='Light up indexed altimeter at this time in s')
        p.add_argument('--apl-map',type=Path,help='Use verified APL projection for fast local inhibition only')
        p.add_argument('--on-path',choices=('point','direct','relay'),default='point',
                       help='L1 to Mi1/Tm3. Relay also uses nonspiking cholinergic outputs. Uncalibrated')
        p.add_argument('--cut',type=int)
        p.add_argument('--restore',type=Path)
        p.add_argument('--end',type=int,required=True)
        p.add_argument('--output',type=Path,required=True)
        run(p.parse_args())
