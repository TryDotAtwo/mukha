"""Does passive throttle resonance or the integration step cause the launch?

Replay each recorded activation at its original time without neural feedback.
The vehicle still applies measured cabin controls every 5 ms. For a free,
one-dimensional slider m x''+b x'+k x=0 has a double pole at b=2 sqrt(m k).
"""
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import DT_S,MotorActivation,_THROTTLE_JOINT
from .diagnostic import rotation
from .live_thermal_bench import source_body,body
from .mission import Mission
from .plant import GRAVITY,RocketPlant
from .rocket_session import BODY,CRAFT


def replay(cabin,drive,factor):
    plant=RocketPlant()
    mission=Mission(plant.state(),(5.,3.),plant.dt)
    stride=round(plant.dt/DT_S)
    if len(drive)%stride:raise ValueError('partial vehicle step')
    def proper(v,dv):
        return tuple(float(x)*1000 for x in rotation(v.quaternion).T@
                     (np.array([0.,0.,-GRAVITY])-dv/plant.dt))
    v=plant.state()
    gravity=proper(v,np.zeros(3))
    cabin.model.opt.timestep=DT_S/factor
    b=cabin.observe()
    state=[]
    vehicle=[]
    for i,(re,rf,le,lf) in enumerate(drive):
        if not i%stride:
            held=b.controls
        activation=MotorActivation(lf_tibia_extensor=le,lf_tibia_flexor=lf,
                                   rf_tibia_extensor=re,rf_tibia_flexor=rf)
        contacts=0
        for sub in range(factor):
            b=cabin.step(activation,effective_gravity_mm_s2=gravity)
            contacts+=sum(p.count for p in b.step_contacts if p.name=='foreleg_throttle_contact')
            state.append((b.throttle_mm,b.left_knee_rad,contacts))
        if (i+1)%stride==0:
            last=v
            v=plant.step(held.throttle,held.pitch,held.yaw,held.roll)
            mission.record(v)
            gravity=proper(v,np.asarray(v.velocity)-last.velocity)
            vehicle.append([*v.applied,v.thrust,v.foot_clearance,v.support_mask])
    return np.array(state),np.array(vehicle),mission.result()


def run():
    source=Path('parent/live')
    original=json.loads((source/'session.json').read_text())
    if original['body_fields']!=list(BODY) or original['vehicle_fields']!=list(CRAFT):raise ValueError('format')
    with np.load(source/'trace.npz') as z:
        drive=z['body'][1:,1:5]
        reference=z['vehicle'][1:,[1,2,3,4,19,22,20]]
    rig=body(source_body(Path('resources').absolute()),0.)
    start=rig.snapshot()
    slider=rig.model.joint(_THROTTLE_JOINT)
    dof=int(slider.dofadr[0])
    data=rig.model
    mass=float(data.body_mass[int(slider.bodyid[0])]+data.dof_armature[dof])
    stiffness=float(data.jnt_stiffness[slider.id])
    old=float(data.dof_damping[dof])
    critical=2*math.sqrt(stiffness*mass)
    low,high=map(float,slider.range)
    print('SLIDER',mass,stiffness,old,critical,low,high)
    summary=dict(context=original['context'],mass=mass,stiffness=stiffness,original=old,
                 critical=critical,lower=low,upper=high,profiles={})
    raw={}
    for name,damping in [('original',old),('critical',critical)]:
        for factor in (1,2):
            data.opt.timestep=DT_S
            data.dof_damping[dof]=damping
            rig.restore(start)
            x,v,m=replay(rig,drive,factor)
            applied=v[:,0]
            if not np.isfinite(v).all():raise ArithmeticError('invalid plant')
            key=name+'_'+str(factor)
            raw[key+'_vehicle']=v
            raw[key+'_body']=x
            first=lambda mask: (float((np.flatnonzero(mask)[0]+1)*DT_S/factor) if mask.any() else None)
            row=dict(dt_s=DT_S/factor,clearance=float(v[:,5].max()),min_slide=float(x[:,0].min()),
                max_slide=float(x[:,0].max()),peak_gas=float(applied.max()),peak_newton=float(v[:,4].max()),
                first_push_s=first(x[:,2]>0),first_under_s=first(x[:,0]<low),first_over_s=first(x[:,0]>high),
                unsupported=int((v[:,6]==0).sum()),first_released_s=first(x[:,0]>0))
            if name=='original' and factor==1:
                row['peak_delta_from_parent']=np.max(abs(v-reference),axis=0).tolist()
                print('PARENT_DELTA',row['peak_delta_from_parent'])
            print('MECHANICS',key,row,flush=True)
            summary['profiles'][key]=row
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/'slider.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'slider.npz',**raw)


if __name__=='__main__':run()
