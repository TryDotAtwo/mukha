"""Replay only the active mechanical window. Separate the integration from its observer."""
from ctypes import CDLL,c_double
from ctypes.util import find_library
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import MotorActivation
from .diagnostic import rotation
from .passive_pitch_contact_check import _cockpit
from .pitch_bench import PitchBench,GRAVITY
from .pitch_snapshot import read
from .registered_gaze import source_body,MANIFEST
from .retinal_slope_check import PARENT
from .vertical_archives import read_archive


SOURCE=('https://github.com/TryDotAtwo/mukha/releases/download/retinal-slope-20261229/retinal-slope.zip',
        '4b870091be54c3a18489ac2c2d83f51e236c979f596cbdd495c14bed804d8712')
fma=CDLL(find_library('m')).fma
fma.argtypes=(c_double,c_double,c_double)
fma.restype=c_double


def dot(a,b,contract):
    total=0.
    for x,y in zip(map(float,a),map(float,b),strict=True):
        total=fma(x,y,total) if contract else total+x*y
    return total


def opening(a,b,fused):
    cross=np.cross(a,b)
    return math.atan2(math.sqrt(dot(cross,cross,fused)),dot(a,b,fused))


def run():
    root=Path('resources')
    root.mkdir(exist_ok=True)
    with read_archive(PARENT) as z:
        cp='combined-abort/'
        meta=json.loads(z.read(cp+'failure.json'))
        state=read(BytesIO(z.read(cp+'prefix/combined/checkpoint.npz')),meta['context'])
        old=np.load(BytesIO(z.read(cp+'partial.npz')),allow_pickle=False)['body']
    with read_archive(SOURCE) as z:
        d='retinal-slope/projected/'
        run=json.loads(z.read(d+'session.json'))
        target=read(BytesIO(z.read(d+'checkpoint.npz')),run['context'])
        new=np.concatenate([np.load(BytesIO(z.read(d+s['path'])),allow_pickle=False)['body']
                            for s in run['segments'] if s['end']<=target.body.tick])
    cfg=meta['context']
    if (cfg['muscle'][0]!='lower' or any(cfg['muscle'][2]) or any(state.pilot.levels)
            or cfg['knee_hypothesis'] or cfg['load_receptors'] or state.pilot.binding!=target.pilot.binding):
        raise ValueError('not a passive trajectory')
    body=_cockpit(source_body(root),MANIFEST,0.,right_knee_model='mirrored_muscles',muscle_step='held')
    body.restore(state.body)
    craft=PitchBench(0.)
    craft.restore(state.plant)
    gravity=state.effective_gravity_mm_s2
    obs={k:[] for k in ('actual','numpy','separate','fma','fsum')}
    rows=[]
    for _ in range(state.body.tick,target.body.tick,cfg['vehicle_ticks']):
        held=body.observe().controls
        for t in range(cfg['vehicle_ticks']):
            frame=body.step(MotorActivation(),gravity)
            x,y,z=body.render_data().xpos[body._right_knee_landmarks]
            a,b=x-y,z-y
            obs['actual'].append(frame.right_knee_opening_rad)
            obs['numpy'].append(math.atan2(float(np.linalg.norm(np.cross(a,b))),float(a@b)))
            obs['separate'].append(opening(a,b,False))
            obs['fma'].append(opening(a,b,True))
            obs['fsum'].append(math.atan2(math.hypot(*np.cross(a,b)),
                                        math.fsum(float(x)*float(y) for x,y in zip(a,b))))
            rows.append((frame.tick,frame.controls.pitch,frame.controls.throttle,
                       *(sum(face) for face in frame.pitch_contact_normal_force_model_units)))
        advanced=craft.step(held.throttle,held.pitch,held.yaw,held.roll)
        gravity=tuple(float(g)*1000 for g in rotation(advanced.quaternion).T @ np.array([0.,0.,-GRAVITY]))
    same=body.snapshot()==target.body
    all_rows=np.asarray(rows)
    crossed={}
    for key,trial in (('before',old),('projected',new)):
        ref=trial[:,1]
        z={}
        for name,values in obs.items():
            a=np.array(values[:len(ref)])
            j=np.flatnonzero(a!=ref)
            z[name]={'mismatches':len(j),'first_tick':int(trial[j[0],0]) if len(j) else None,
                     'max_rad':float(np.max(np.abs(a-ref)))}
        crossed[key]=dict(n=len(ref),observers=z,
            other_fields_exact=np.array_equal(all_rows[:len(ref)],trial[:,[0,2,3,4,5]]))
    result=dict(before=PARENT,projected=SOURCE,begin=state.body.tick,end=target.body.tick,
          native_integration_bytes=same,same_plant=craft.snapshot()==target.plant,
          disagreement_ticks=(old[old[:,1]!=new[:len(old),1],0].astype(int).tolist()),
          same_observer_inputs=True,comparisons=crossed)
    print('KNEE',json.dumps(result,allow_nan=False))
    if (not same or not result['same_plant'] or any(not x['other_fields_exact'] for x in crossed.values())
            or obs['actual']!=obs['separate'] or crossed['projected']['observers']['actual']['mismatches']):
        raise ArithmeticError('physical integration or measured opening changed')


if __name__=='__main__':run()
