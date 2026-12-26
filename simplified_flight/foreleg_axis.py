"""Mechanical reach with the same recorded neural commands across layouts."""
from pathlib import Path
import json
import sys
import numpy as np

from .cockpit import _THROTTLE_JOINT
from .live_thermal_bench import body,source_body
from .pad_geometry import replay_recorded
from .rocket_session import BODY,CRAFT


def run(chem,layouts):
    src=Path('parent')
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    p=json.loads((src/'display.json').read_text())
    if p['body_fields']!=list(BODY) or p['vehicle_fields']!=list(CRAFT) or p['context']['condition']!='sham-'+chem:
        raise ValueError('wrong observation')
    xml=source_body(Path('resources'))
    dt=p['context']['vehicle_dt_s']
    report={}
    raw={}
    for layout in layouts:
        cabin=body(xml,0.,throttle_damping='critical',throttle_axis=layout)
        model=cabin.model
        axis=cabin.render_data().xaxis[model.joint(_THROTTLE_JOINT).id].tolist()
        q0=cabin.observe()
        group=report[layout]=dict(axis=axis,model=cabin.model_identity,initial_slide=q0.throttle_mm)
        print('EQUILIBRIUM',chem,layout,axis,q0.throttle_mm,q0.controls.throttle)
        def replay(branch,previous=None):
            rows=[]
            def capture(r,b):
                contact=sum(pair.count for pair in b.step_contacts if pair.name=='foreleg_throttle_contact')
                rows.append((b.tick,b.throttle_mm,b.left_knee_rad,contact,b.controls.throttle))
            capture(cabin,cabin.observe())
            with np.load(src/(branch+'.npz')) as z:
                v=z['vehicle']
                replay_recorded(cabin,z['body'],v,dt,prior=previous,observe=capture)
            a=raw[layout+'_'+branch]=np.array(rows)
            stride=round(len(a[1:])/(len(v)-1))
            low,high=model.joint(_THROTTLE_JOINT).range
            b=a[1:]
            contacts=b[b[:,3]>0,0]
            stats=dict(applied_peak=float(a[:-1:stride,-1].max()),contacts=len(contacts),
                       first=int(contacts[0]) if len(contacts) else None,last=int(contacts[-1]) if len(contacts) else None,
                       travel=[float(b[:,1].min()),float(b[:,1].max())],
                       outside=int(((b[:,1]<low)|(b[:,1]>high)).sum()))
            group[branch]=stats
            print('SLIDE',chem,layout,branch,stats)
            return v[-2],a[:-1:stride,-1]
        prior,_=replay('wait')
        saved=cabin.snapshot()
        _,a=replay('display',prior)
        cabin.restore(saved)
        _,b=replay('dark',prior)
        group['delta']=float(np.max(abs(a-b)))
        print('AXIS',chem,layout,axis,group['delta'])
    np.savez_compressed(out/'axes.npz',**raw)
    (out/'axes.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or ('tangent','acceleration'))
