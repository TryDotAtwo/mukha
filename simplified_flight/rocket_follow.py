"""Continue a live bilateral takeoff to the passive reference's first contact."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .mission import Mission,START_CUE_S
from .pitch_session import restore,setup
from .pitch_snapshot import save
from .plant import RocketState
from .rocket_session import segment,CRAFT


def score_prefix(prefix,sim):
    with np.load(prefix/'trace.npz') as z:
        rows=z['vehicle']
    dt=sim.plant.dt
    def state(a):
        tick=int(a[0])
        return RocketState(tick,tick*dt,tuple(a[5:8]),tuple(a[8:12]),tuple(a[12:15]),
                           tuple(a[15:18]),float(a[18]),float(a[19]),int(a[20]),bool(a[21]),
                           float(a[22]),None,tuple(a[1:5]))
    scorer=Mission(state(rows[0]),sim.target_xy,dt)
    for row in rows[1:]:
        v=state(row)
        if not scorer.state.support_mask and (v.support_mask or v.hull_contact):
            raise ValueError('unrecorded prefix impact')
        scorer.record(v)
    if state(rows[-1])!=sim.plant.state(): raise ArithmeticError('wrong physical continuation')
    return scorer


class NoFutureMotorEvents:
    """Only previously accumulated muscle state decays in this physical control."""
    def __init__(self,real):
        self.real=real
        self.silence=np.zeros((1,len(real.observe)),np.uint8)

    def advance(self,tick,observation,*,induction):
        if induction:raise ValueError('control is induction off')
        return self.real._commands(self.silence)[0]


def recover_exposure(mapper,identity,files):
    """Legacy parents contain an exact digest but no optical reference."""
    for source in files:
        with np.load(source,allow_pickle=False) as z:
            if z['identity'].item()!=identity:continue
            if z['vision'].item()!=mapper._vision.identity or not np.array_equal(z['indices'],mapper._indices):
                raise ValueError('different retinal projection')
            difference={}
            for k,sampler in enumerate(mapper._vision._samplers):
                for field in ('rows','columns','weights'):
                    key=f'{k}_{field}'
                    delta=z[key]-getattr(sampler,field)
                    difference[key]=(int(np.count_nonzero(delta)),float(np.max(abs(delta))))
            delta=z['baseline']-mapper.reference()
            difference['baseline']=(int(np.count_nonzero(delta)),float(np.max(abs(delta))))
            mapper.restore_reference(z['baseline'],identity)
            print('EXPOSURE',str(source),mapper.identity,difference,flush=True)
            return
    if mapper.identity!=identity: raise ValueError('original adaptation not recovered')


def run(*,withdraw=False):
    prefix=Path('parent/live')
    p=json.loads((prefix/'session.json').read_text())
    if p['vehicle_fields']!=list(CRAFT) or p['segment']['start']!=0:
        raise ValueError('different prefix structure')
    condition=p['context']['condition']
    sim,context,_=setup(Path('resources'),condition,0.,reuse=False,occluded=False,ground=True)
    earlier=p['context']
    mapping=sim.pilot.projector.mapper
    recover_exposure(mapping,earlier['vision'],sorted(Path('candidates').rglob('projection.npz')))
    context['vision']=mapping.identity
    different={key:(earlier.get(key),context.get(key)) for key in earlier.keys()|context.keys()
               if earlier.get(key)!=context.get(key)}
    print('CONTEXT_DIFF',different,'vision',context['vision'],'circuit',context['circuit'],flush=True)
    if different:
        raise ValueError(('configuration changed',sorted(different)))
    restore(sim,context,prefix/'end.npz')
    cp=sim.checkpoint()
    initial=sim.plant.state()
    if initial.support_mask or initial.hull_contact or initial.foot_clearance<=0:
        raise ValueError('no free parent')
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    live=score_prefix(prefix,sim)
    passive=score_prefix(prefix,sim)
    ref=[]
    real=sim.pilot
    # No optical or neural state is generated in the mechanics-only control.
    # Keep the actual activations, all contact states and measured controls.
    if sim._advance_held is not None: raise ValueError('single-tick cockpit required')
    sim.pilot=NoFutureMotorEvents(real)
    while passive.state.time<START_CUE_S:
        v,b=sim.advance()
        passive.record(v)
        ref.append([v.tick,*v.applied,v.thrust,v.foot_clearance,v.velocity[2],v.support_mask])
        if v.impact is not None: break
    end=b.tick
    release=asdict(passive.result())
    sim.pilot=real
    sim.restore(cp)
    if sim.plant.state()!=initial: raise ArithmeticError('coast contaminated the start')
    if withdraw:
        sim.pilot.thermal=None
        context.update(receptors='no external VP2 current',withdrawal_tick=cp.body.tick)
    tail=segment(sim,condition.split('-',1)[0],end,out/'trace.npz',on_step=live.record)
    save(out/'end.npz',context,sim.checkpoint(),mapper=mapping)
    info=dict(context=context,vehicle_fields=CRAFT,segment=tail,
              prefix_tick=cp.body.tick,passive=release,live=asdict(live.result()),
              end_by='passive first contact' if passive.state.impact is not None else 'cue',
              passive_fields=['tick','throttle','pitch','yaw','roll','thrust','clearance','vz','support_mask'],
              passive_trace=ref)
    for key in ('passive','live'): print('OBSERVE',condition,key,info[key],flush=True)
    print('FOLLOW',condition,cp.body.tick,end,info['end_by'],sim.plant.state().foot_clearance)
    (out/'session.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--withdraw',action='store_true')
    run(withdraw=p.parse_args().withdraw)
