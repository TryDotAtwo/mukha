"""Analytic Fe–Ti angle support and a body-only continuation of a saved interval."""
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from .cockpit import MotorActivation, KNEE_OPENING
from .molecular_session import body_sample, body_trace
from .passive_pitch_contact_check import _cockpit
from .pitch_snapshot import read
from .registered_gaze import MANIFEST, XML

# Sapkal et al. 2024, muscle imaging preparation. Approximate, in degrees.
SAPKAL={'flexed':(10.,27.), 'extended':(123.,147.)}


def unit(v):
    return v/math.sqrt(float(v@v))


def orbit(body,side):
    m=body.model
    d=body.render_data()
    p,h,t=(m.body(side+'F'+name).id for name in ('Femur','Tibia','Tarsus1'))
    j=m.joint('joint_'+side+'FTibia_pitch').id
    other=np.flatnonzero(m.jnt_bodyid==t)
    if not (m.body_parentid[h]==p and m.body_parentid[t]==h and m.jnt_bodyid[j]==h
            and m.body_jntnum[h]==1 and m.jnt_limited[j] and m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE
            and not np.any(m.jnt_pos[j]) and not np.any(m.jnt_pos[other])
            and np.all(m.jnt_type[other]==mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError('need a bounded hinge through the tibia landmark and fixed distal origin')
    a=unit(d.xpos[p]-d.xpos[h])
    b=unit(d.xpos[t]-d.xpos[h])
    n=unit(d.xaxis[j])
    q0=float(d.qpos[m.jnt_qposadr[j]])
    low,high=map(float,m.jnt_range[j])
    base=float(a@n)*float(b@n)
    c=float(a@b)-base
    s=float(a@np.cross(n,b))
    phase=q0+math.atan2(s,c)
    points=[low,high]
    for k in range(math.ceil((low-phase)/math.pi),math.floor((high-phase)/math.pi)+1):
        points.append(phase+k*math.pi)
    def angle(q,project=False):
        v=c*math.cos(q-q0)+s*math.sin(q-q0)
        v=v/math.hypot(c,s) if project else base+v
        return math.acos(min(1.,max(-1.,v)))
    def angles(project):
        vals=[math.degrees(angle(q,project)) for q in points]
        lo,hi=min(vals),max(vals)
        overlaps={}
        for k,(l,h) in SAPKAL.items():
            overlaps[k]=[max(lo,l),min(hi,h)] if max(lo,l)<=min(hi,h) else None
        return dict(at_candidates_deg=vals,interval_deg=[lo,hi],overlap_deg=overlaps)
    return angle,dict(q_range_rad=[low,high],initial_q_rad=q0,
        cos_coefficients=[base,c,s],candidate_q_rad=points,
        space=angles(False),hinge_plane=angles(True))


def measure(inputs,session):
    meta=json.loads((session/'session.json').read_text())
    cfg=meta['context']
    state=read(session/'checkpoint.npz',cfg)
    end=read(session/'end.npz',cfg)
    first=state.body.tick
    last=end.body.tick
    if (last-first!=cfg['vehicle_ticks'] or first%cfg['vehicle_ticks'] or
            cfg['muscle'][0]!='lower' or any(cfg['muscle'][2]) or any(state.pilot.levels)
            or any(end.pilot.levels) or state.pilot.binding!=end.pilot.binding):
        raise ValueError('requires a single passive vehicle interval')
    body=_cockpit(inputs/'flymimic/assets/models'/XML,MANIFEST,0.,
                  right_knee_model='mirrored_muscles',muscle_step='held')
    body.restore(state.body)
    expected=[]
    for segment in meta['segments']:
        if segment['end']>first and segment['start']<last:
            with np.load(session/segment['path'],allow_pickle=False) as z:
                ref=z['body']
                expected.extend(ref[(first<ref[:,0])&(ref[:,0]<=last)])
    sides={s:orbit(body,s) for s in ('L','R')}
    initial=body.observe()
    frames=[initial]+[body.step(MotorActivation(),state.effective_gravity_mm_s2)
                      for _ in range(last-first)]
    trace=body_trace([body_sample(r) for r in frames[1:]])
    old=np.asarray(expected)
    obs=trace['body']
    if (obs.shape!=old.shape or obs.dtype!=old.dtype or obs.tobytes()!=old.tobytes()
            or body.snapshot()!=end.body):
        raise ArithmeticError('saved observations or terminal physical state changed')
    out={}
    for side,name in [('L','left'),('R','right')]:
        angle,details=sides[side]
        q=[getattr(r,name+'_knee_rad') for r in frames]
        v=[getattr(r,name+'_knee_opening_rad') for r in frames]
        series=trace['left_opening_rad'] if side=='L' else trace['body'][:,1]
        if not np.array_equal(series,v[1:]):
            raise ArithmeticError('wrong time or side')
        lo,hi=details['q_range_rad']
        out[side]=dict(**details,observed_q_rad=[min(q),max(q)],
            observed_opening_deg=[math.degrees(min(v)),math.degrees(max(v))],
            outside_nominal=sum(not lo<=x<=hi for x in q),
            max_absolute_geometry_residual_rad=max(abs(angle(x)-y) for x,y in zip(q,v)),
            values_q_and_opening_rad=list(zip(q,v)))
    return dict(body=body.model_identity,observer=KNEE_OPENING,source_postures_deg=SAPKAL,
                inclusive_tick_range=[first,last],sides=out,
                continuation_rows_equal_bytes=len(obs),terminal_body_equal=True,
                muscle_scope='passive zero levels',camera_registered=False,
                neural_rerun=False)


if __name__=='__main__':
    print(json.dumps(measure(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
