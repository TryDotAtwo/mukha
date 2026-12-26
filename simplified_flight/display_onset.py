"""The first visible altimeter sample can occur only in the cue branch."""
from dataclasses import asdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from .mission import Mission,START_CUE_S,DURATION_S
from .pitch_session import setup,restore,DT_S
from .pitch_snapshot import save
from .rocket_session import segment,CRAFT,BODY


def run(chem):
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    sim,context,_=setup(Path('resources'),'sham-'+chem,0.,reuse=False,occluded=False,ground=True,
                        throttle_damping='critical',display_start=START_CUE_S)
    start=round(START_CUE_S/DT_S)
    if start%sim.eye_ticks or start*DT_S!=START_CUE_S:raise ValueError('unaligned display onset')
    end=start+round(.350/DT_S) # same response window as the pad experiment
    m=Mission(sim.plant.state(),sim.target_xy,sim.plant.dt)
    pre=segment(sim,'sham',start,out/'wait.npz',on_step=m.record)
    mapper=sim.pilot.projector.mapper
    save(out/'pad.npz',context,sim.checkpoint(),mapper=mapper)
    info=dict(context=context,vehicle_fields=CRAFT,body_fields=BODY,wait=pre,arms={},
              before=dict(liftoff=m.lift_off,failure=m.failure,peak=m.peak))
    print('WAIT',chem,info['before'],pre['thrust_to_weight'],pre['motor_counts'],flush=True)
    readings={}
    for arm,on in (('display',START_CUE_S),('dark',DURATION_S)):
        restore(sim,context,out/'pad.npz')
        sim.optics.altimeter_start_s=on
        scorer=deepcopy(m)
        output=out/(arm+'.npz')
        r=segment(sim,'sham',end,output,on_step=scorer.record)
        info['arms'][arm]=dict(display_start=on,flight=r,liftoff=scorer.lift_off,
                               first_failure=scorer.failure,mission_at_end=asdict(scorer.result()))
        with np.load(output) as z:
            if z['frames'][0]!=start:raise ValueError('missing first exposure')
            readings[arm]={k:z[k] for k in ('eyes','body','vehicle','events')}
    a,b=readings['display'],readings['dark']
    def sample(x):
        from types import SimpleNamespace
        eyes=SimpleNamespace(left_rgb=x['eyes'][0,0],right_rgb=x['eyes'][0,1])
        return mapper.project(eyes)[1]
    diff=sample(a)-sample(b)
    if not np.array_equal(a['body'][0],b['body'][0]) or not np.array_equal(a['vehicle'][0],b['vehicle'][0]):
        raise ArithmeticError('unmatched fork')
    def first(field,columns):
        x,y=a[field],b[field]
        changed=np.flatnonzero(np.any(x[:,columns]!=y[:,columns],axis=1))
        return int(x[changed[0],0]) if len(changed) else None
    def mismatch(allowed=None):
        def times(row):
            return {(int(t),int(i)) for t,i in row['events'] if allowed is None or i in allowed}
        return min(times(a)^times(b),default=None)
    summary=dict(pixels=[int(np.any(x!=y,axis=2).sum()) for x,y in zip(a['eyes'][0],b['eyes'][0])],
        different_receptors=int(np.count_nonzero(diff)),peak_contrast=float(np.max(abs(diff))),
        first_spike=mismatch(),first_motor=mismatch(set(sum(sim.pilot.groups,()))),
        first_activation=first('body',slice(1,5)),first_measured=first('body',slice(-4,None)),
        first_applied_vehicle_tick=first('vehicle',slice(1,5)),
        max_commands=np.max(abs(a['vehicle'][:,1:5]-b['vehicle'][:,1:5]),axis=0).tolist())
    info['effect']=summary
    print('DISPLAY',chem,summary,flush=True)
    (out/'display.json').write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1])
