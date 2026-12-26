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
        def replay(branch,previous=None,*,release=False):
            rows=[]
            def capture(r,b):
                contact=sum(pair.count for pair in b.step_contacts if pair.name=='foreleg_throttle_contact')
                gap=0.
                if layout=='grip':
                    foot,lever=[r._view.site(k).xpos for k in ('toe_grip','lever_grip')]
                    gap=float(np.linalg.norm(foot-lever))
                rows.append((b.tick,b.throttle_mm,b.left_knee_rad,contact,gap,b.controls.throttle))
            capture(cabin,cabin.observe())
            with np.load(src/(branch+'.npz')) as z:
                v=z['vehicle']
                poses=z['body']
                if release:
                    from .resident_pilot import MUSCLE_DECAY
                    poses[1:,3:5]=poses[0,3:5]*MUSCLE_DECAY**np.arange(1,len(poses))[:,None]
                    branch='no_more_left_events'
                replay_recorded(cabin,poses,v,dt,prior=previous,observe=capture)
            a=raw[layout+'_'+branch]=np.array(rows)
            stride=round(len(a[1:])/(len(v)-1))
            low,high=model.joint(_THROTTLE_JOINT).range
            b=a[1:]
            contacts=b[b[:,3]>0,0]
            stats=dict(applied_peak=float(a[:-1:stride,-1].max()),contacts=len(contacts),
                       first=int(contacts[0]) if len(contacts) else None,last=int(contacts[-1]) if len(contacts) else None,
                       travel=[float(b[:,1].min()),float(b[:,1].max())],
                       outside=int(((b[:,1]<low)|(b[:,1]>high)).sum()))
            if layout=='grip':
                stats.update(max_gap_mm=float(a[:,4].max()),final_command=float(a[-1,-1]))
            group[branch]=stats
            print('SLIDE',chem,layout,branch,stats)
            return v[-2],a[:-1:stride,-1]
        prior,_=replay('wait')
        saved=cabin.snapshot()
        _,a=replay('display',prior)
        cabin.restore(saved)
        _,b=replay('dark',prior)
        group['delta']=float(np.max(abs(a-b)))
        if layout=='grip':
            cabin.restore(saved)
            _,control=replay('display',prior,release=True)
            group['active_difference']=float(max(abs(a-control)))
            print('GRIP',chem,group['delta'],group['active_difference'],float(a[-1]),float(control[-1]))
        print('AXIS',chem,layout,axis,group['delta'])
    np.savez_compressed(out/'axes.npz',**raw)
    (out/'axes.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or ('tangent','acceleration'))
