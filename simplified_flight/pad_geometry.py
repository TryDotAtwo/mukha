"""Replay a recorded cabin. Test contact and the mechanical input limits separately."""
import json
from pathlib import Path
import sys
import numpy as np

from .cockpit import DT_S,MotorActivation,_foot_bounds
from .diagnostic import rotation
from .live_thermal_bench import body,source_body
from .plant import GRAVITY,RocketPlant
from .rocket_session import CRAFT,BODY


def gravity(row,prev,dt):
    change=0. if prev is None else (row[12:15]-prev[12:15])/dt
    value=rotation(tuple(row[8:12])).T@(np.array([0.,0.,-GRAVITY])-change)
    return tuple(x*1000. for x in value)


def motor(row):
    re,rf,le,lf=map(float,row[1:5])
    return MotorActivation(lf_tibia_extensor=le,lf_tibia_flexor=lf,
                           rf_tibia_extensor=re,rf_tibia_flexor=rf)


def replay_recorded(rig,poses,vehicle,dt,prior=None,observe=None):
    stride=round(dt/DT_S)
    if (len(poses)-1!=(len(vehicle)-1)*stride or
        not np.array_equal(poses[::stride,0],vehicle[:,0]*stride)):
        raise ValueError('incompatible cockpit and vehicle clocks')
    if rig.observe().tick!=poses[0,0]:raise ValueError('wrong replay anchor')
    deviations=[]
    for i,row in enumerate(poses[1:]):
        j=i//stride
        if not i%stride:
            acceleration=gravity(vehicle[j],vehicle[j-1] if j else prior,dt)
        b=rig.step(motor(row),effective_gravity_mm_s2=acceleration)
        if b.tick!=row[0]:raise ArithmeticError('time drift')
        deviations.append((b.left_knee_rad-row[5],b.right_knee_opening_rad-row[6],
                           b.throttle_mm-row[7],b.stick_rad[1]-row[8]))
        if observe is not None:observe(rig,b)
    return np.max(abs(np.asarray(deviations)),axis=0).tolist()


def separation(rig,b):
    data=rig._view  # produced by observe after each step
    low,high=_foot_bounds(rig.model,data,'LFTarsus5_geom')
    idx=rig.model.geom('throttle_pad').id
    size=rig.model.geom_size[idx]
    center=data.geom_xpos[idx]
    # Signed separation from the AABB of the unrotated pad. Positive on
    # even one axis suffices to exclude contact. Save direction and endpoints.
    gaps=np.maximum(center-size-high,low-(center+size))
    return [b.tick,*low,*high,*center,*size,*gaps,b.left_knee_rad,b.throttle_mm,
            sum(p.count for p in b.step_contacts if p.name=='foreleg_throttle_contact')]


def run(chem):
    src=Path('parent')
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    info=json.loads((src/'display.json').read_text())
    if (info['body_fields']!=list(BODY) or info['vehicle_fields']!=list(CRAFT)
            or info['context']['condition']!='sham-'+chem):raise ValueError('different session')
    rig=body(source_body(Path('resources')),0.,throttle_damping=info['context']['throttle_damping'])
    dt=info['context']['vehicle_dt_s']
    with np.load(src/'wait.npz') as z:
        v=z['vehicle']
        err=replay_recorded(rig,z['body'],v,dt)
    anchor=rig.snapshot()
    acc=gravity(v[-1],v[-2],dt)
    result=dict(prefix_error=err,arms={})
    raw={}
    print('REPLAY_BODY',chem,err)
    with np.load(src/'display.npz') as z:
        poses,vehicles=z['body'],z['vehicle']
    for name,excite in [('measured',None),('idle',(0.,0.)),('extend',(1.,0.)),('flex',(0.,1.))]:
        rows=[separation(rig,rig.restore(anchor))]
        if excite is None:
            result['response_error']=replay_recorded(rig,poses,vehicles,dt,prior=v[-2],
                                      observe=lambda r,b:rows.append(separation(r,b)))
        else:
            act=MotorActivation(lf_tibia_extensor=excite[0],lf_tibia_flexor=excite[1])
            for _ in poses[1:]:
                rows.append(separation(rig,rig.step(act,effective_gravity_mm_s2=acc)))
        a=raw[name]=np.array(rows)
        if not np.isfinite(a).all():raise ArithmeticError('geometry')
        s=dict(initial_separation=a[0,13:16].tolist(),min_gap_by_axis=a[1:,13:16].min(axis=0).tolist(),
               min_max_gap=float(a[1:,13:16].max(axis=1).min()),
               contact_ticks=int(np.count_nonzero(a[1:,-1])),peak_slider=float(a[1:,-2].max()),
               q_range=[float(a[:,16].min()),float(a[:,16].max())])
        result['arms'][name]=s
        print('REACH',chem,name,s)
    (out/'geometry.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'geometry.npz',**raw)


if __name__=='__main__':run(sys.argv[1])
