"""Mechanics of unassigned DProN outputs. No assumed axon gain or chosen mapping."""
from fractions import Fraction
from itertools import permutations
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .embodied import EmbodiedFlight
from .foreleg_readout import inventory, ForelegDecoder
from .motor_study import ARCHIVE, schedules
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .pitch_crossed import GRAPH_ID, read_archive
from .registered_gaze import MANIFEST, source_body


LABEL = 'Tergopleural/Pleural promotor MN'
BRANCHES = ('tergopleural_promotor_a','tergopleural_promotor_b','pleural_promotor')
AXES = ('roll','yaw','pitch')


def rank_evidence(columns):
    # Exact determinant of the *returned* floats. Record its size relative
    # to cancellation, without classifying small values as zeros.
    x = [[Fraction(float(e)) for e in row] for row in columns]
    signed = [math.prod(x[i][p[i]] for i in range(3)) *
              (-1)**sum(a>b for i,a in enumerate(p) for b in p[i+1:])
              for p in permutations(range(3))]
    scale = sum(map(abs,signed))
    return dict(independent=bool(sum(signed)),det=float(sum(signed)),
        det_over_absolute_terms=float(sum(signed)/scale) if scale else 0.)


def forward_axis(m,d,side):
    # Along the right fork normal or left throttle slide. Endpoints at
    # the same q and v cancel velocity terms in differential acceleration.
    jac = np.empty((3,m.nv))
    handle = 'stick_handle' if side=='R' else 'throttle_pad'
    def position(name):
        mj.mj_jacGeom(m,d,jac,None,m.geom(name).id)
        return jac.copy()
    toe = position(side+'FTarsus5_geom')
    pad = position(handle)
    if side=='R':
        axis=d.geom(handle).xmat.reshape(3,3)[:,0]
    else:
        axis=d.xaxis[m.joint('throttle_slide').id]
    return axis @ (toe-pad)


def probe(rig,side):
    m=rig.model
    d=rig.render_data()  # scratch, same q,v and solver warm start for all alternatives
    aim=forward_axis(m,d,side)
    prefix=side+'F'
    slots=[m.joint('joint_'+prefix+'Coxa_'+a).dofadr[0] for a in AXES]
    vectors=[]
    for branch in BRANCHES:
        i=m.actuator(prefix+'C_'+branch).id
        j=m.actuator_actadr[i]
        if (j<0 or m.actuator_actearly[i] or m.actuator_actnum[i]!=1 or
              m.actuator_gaintype[i]!=mj.mjtGain.mjGAIN_MUSCLE):
            raise ValueError('requires delayed muscle actuation')
        def read(value):
            v=rig.render_data()
            v.act[j]=value
            mj.mj_forward(m,v)
            return v.qfrc_actuator[slots].copy(), float(v.actuator_force[i]), \
                   v.qacc_smooth.copy(), v.qacc.copy()
        q0,f0,u0,a0=read(0.)
        q1,f1,u1,a1=read(1.)
        if f1>f0:
            raise ArithmeticError('muscle pushes')
        vectors.append(dict(torque=(q1-q0).tolist(),tension=f0-f1,
                            free=float(aim@(u1-u0)), constrained=float(aim@(a1-a0))))
    return dict(vectors=vectors,**rank_evidence([x['torque'] for x in vectors]))


class Recorded:
    def __init__(self, decoder, journal):
        self.decoder,self.journal=decoder,journal
        self.tick=0

    def advance(self,tick,observation,*,induction):
        if tick!=self.tick or induction:
            raise ValueError('wrong archived clock')
        self.tick+=1
        return self.decoder.step(self.journal.get(tick,()))


def summary(probes):
    result=dict(events=sum(len(p['units']) for p in probes),states=len(probes))
    if not probes:
        return result
    result.update(first=probes[0],independent=sum(p['independent'] for p in probes),
                  minimum_relative_det=min(abs(p['det_over_absolute_terms']) for p in probes),
                  silent_branches=[sum(p['vectors'][i]['tension']==0 for p in probes)
                                   for i in range(len(BRANCHES))])
    for field in ('free','constrained'):
        values=np.array([[v[field] for v in p['vectors']] for p in probes])
        both=(values.min(1)<0)&(values.max(1)>0)
        result[field]=dict(low=values.min(0).tolist(),high=values.max(0).tolist(),
                           opposite=int(both.sum()),strict_positive=int((values.min(1)>0).sum()),
                           strict_negative=int((values.max(1)<0).sum()))
    return result


def run():
    events,n=schedules()
    rows=inventory()
    pro={b:dict(side=r['somaSide'],group=r['mancGroup']) for b,r in rows.items()
         if r['somaNeuromere']=='T1' and r['exitNerve']=='DProN' and r['source_type_label']==LABEL}
    if not pro or not all(r['side'] in ('R','L') for r in pro.values()):
        raise ValueError('DProN anatomy')
    with read_archive(ARCHIVE) as z:
        parent=json.loads(z.read('foreleg-nerve/nerve.json'))
    root=Path('resources')
    root.mkdir(exist_ok=True)
    xml=source_body(root)
    report=dict(graph=GRAPH_ID,source=ARCHIVE,engine=mj.__version__,units=pro,
                branches=BRANCHES,axes=AXES,baseline='nerve, archived_twitch, held',
                accepted_mapping=False,closed_loop=False,poses={})
    details={}
    for name,history in events.items():
        angle=parent['cases'][name+'_'+name+'_intact']['pose_deg']
        rig=prepare_passive_pitch_start(xml,MANIFEST,angle,
                  right_knee_model='mirrored_muscles',muscle_step='held')
        decoder=ForelegDecoder(rows,'nerve',drive='archived_twitch')
        if pro.keys()&decoder.channels.keys():
            raise ValueError('promotor already included in reference')
        sim=EmbodiedFlight(PitchBench(math.radians(angle)),rig,Recorded(decoder,history),(5.,3.))
        sides={'L':[],'R':[]}
        def measure(state):
            by_side={s:[] for s in sides}
            for b in history.get(state.tick-1,()):
                if b in pro:
                    by_side[pro[b]['side']].append(b)
            for side,ids in by_side.items():
                if ids:
                    sides[side].append(dict(tick=state.tick,units=ids,**probe(rig,side)))
        if n%sim.neural_ticks:
            raise ValueError('partial plant interval')
        for _ in range(n//sim.neural_ticks):
            sim.advance(observe_body_step=measure)
        details[name]=sides
        report['poses'][name]=dict(degrees=angle,model=rig.model_identity,ticks=n,
                   sides={s:summary(v) for s,v in sides.items()})
    for path,value in (('promotor.json',report),('promotor_detail.json',details)):
        Path(path).write_text(json.dumps(value,allow_nan=False)+'\n')
    print('PROMOTOR',json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':
    run()
