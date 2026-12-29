"""Identify the unsupported input without editing the circuit or restarting its prefix."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .combined_session_check import PARENT,observations
from .gamma_session_check import bounds
from .live_gamma1 import H,GROUPS
from .molecular_session import setup,resume,BASE
from .point_frontier import chemistry
from .retinal_vertical import staged
from .thermal_escape_replay import DELAY
from .vertical_archives import read_archive


def run():
    cut,end=bounds()
    root=Path('resources')
    cp,=Path('prefix').rglob('checkpoint.npz')
    rig,ctx,arm=setup(SimpleNamespace(inputs=root,reuse=False,tilt=12.,on_path='relay',
        condition='sham-no_current',motor_transfer='lower',excitation=None,occluded=False,
        knee_input=None,apl_map=Path('parent/apl.npz'),artificial_gamma1='inference'))
    resume(rig,ctx,cp)
    c=rig.pilot.circuit
    if c.tick!=cut or arm!='sham':
        raise ValueError('different history')
    before=c.checkpoint()
    c.retina.plan(cut,'batch')
    c.plan_delivery(end,folder=root)
    previous=[]
    checks=[]
    for p in sorted(cp.parent.glob('ticks-*.npz'),key=lambda p:int(p.stem.split('-')[1])):
        t,k=map(int,p.stem.split('-')[1:])
        if t!=sum(n for n,_ in checks): raise ValueError('prefix gap')
        with np.load(p,allow_pickle=False) as f:
            previous.append(f['events'])
        checks.append((k-t,p))
    last=sum(n for n,_ in checks)
    if not cut<last<end:raise ValueError('missing active overlap')
    body=[]
    vehicle=[]
    def record(row):
        front,rear=(sum(face) for face in row.pitch_contact_normal_force_model_units)
        body.append((row.tick,row.right_knee_opening_rad,row.controls.pitch,row.controls.throttle,front,rear))
    matched=[]
    try:
        while c.tick<end:
            prior=rig.cockpit.observe().controls.pitch
            craft,row=rig.advance(induction=False,temperature_c=BASE,observe_body_step=record)
            vehicle.append((craft.tick,prior,rig.plant.pitch_rad,rig.plant.velocity,BASE))
            if c.tick==last:
                with np.load(checks[-1][1],allow_pickle=False) as f:
                    for key,q in dict(events=c.journal,volts=c.volts,body=body,vehicle=vehicle).items():
                        a,b=f[key],np.asarray(q)
                        if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
                            raise ArithmeticError(('first resumed segment differs',key))
                        matched.append(key)
                import math
                tau,=set(GROUPS[:,2])
                marks=before.local[0][:,2].copy()
                for _ in range(last-cut):marks*=math.exp(-H/tau)
                if not np.array_equal(marks,c.local.checkpoint()[0][:,2]):
                    raise ArithmeticError('new induction')
    except ValueError as exc:
        if str(exc)!='external receptor received unsupported point input':raise
    else:
        raise AssertionError('failed to reproduce unsupported input')
    t=c.tick
    if t<last or not matched or c.valid:raise ValueError('unmatched overlap or valid contaminated state')
    rows=np.flatnonzero(c.external & (c.inbox!=0))
    if not len(rows):raise ValueError('no point arrivals')
    events=np.asarray(c.journal,np.int64).reshape(-1,2)
    np.savez_compressed('partial.npz',events=events,volts=np.asarray(c.volts),
                        body=np.asarray(body),vehicle=np.asarray(vehicle))
    all_events=np.concatenate([np.concatenate(previous)[np.concatenate(previous)[:,0]<cut],events])
    arrivals=set(map(int,all_events[all_events[:,0]==t-DELAY,1]))
    anatomy,_,_,_=staged(root)
    _,labels,_=chemistry(anatomy,root)
    csr=c.topology.delivery_graph.csr
    affected=[]
    for y in rows:
        bodyid=int(anatomy.ids[y])
        send=[]
        for x,e,n in anatomy.inputs(bodyid):
            i=anatomy.lookup[x]
            if x in arrivals and c.units[i] and csr.data[e]:
                if csr.data[e]!=n or int(csr.indices[e])!=i: raise ValueError('different pair')
                send.append(dict(pre=int(x),kind=anatomy.kind.get(x),transmitter=labels[i],contacts=int(n),
                    edge=int(e),spike=t-DELAY,contribution=float(n*c.units[i])))
        if sum(u['contribution'] for u in send)!=c.inbox[y]:
            raise ValueError('unexplained receptor inbox')
        affected.append(dict(post=bodyid,kind=anatomy.kind.get(bodyid),inbox=float(c.inbox[y]),sources=send))
    ids=set(ctx['apl']['ids'])
    with read_archive(PARENT) as z:
        base=[]
        for folder in ('induce','express'):
            d='gamma1-session/'+folder+'/'
            meta=json.loads(z.read(d+'session.json'))
            if any(v!=meta['context'].get(k) for k,v in ctx.items()
                   if k not in ('graded','spatial_apl','circuit','apl')):
                raise ValueError('different control')
            q=observations(meta,lambda name:BytesIO(z.read(d+name)),end=cut if folder=='induce' else end)
            base.extend(map(tuple,q[q[:,0]<t].tolist()))
    prior=set(base)
    now=set(map(tuple,all_events.tolist()))
    diff=sorted((s,x) for s,x in prior^now if x not in ids)
    bnd=c.topology.apl[0]
    inputs=set(anatomy.ids[bnd.edge_pre[np.isin(bnd.edge_post,c.feedback.indices)]])-ids
    first=min(s for s,x in prior|now if x in inputs)
    first_possible=first+2*(DELAY+1)
    sources={u['pre'] for item in affected for u in item['sources']}
    result=dict(phase='receptor-arrival',requested_end=end,first_failure_tick=t,context=ctx,
        checkpoint=cut,point_pending=sum(map(len,before.pending)),
        local_pending=int(np.count_nonzero(before.local[1])),
        apl_pending=[int(np.count_nonzero(q)) for v,g,q in before.apl],
        marked=int(np.count_nonzero(before.local[0][:,2])),
        overlap_end=last,overlap_exact=matched,passive_exact_until=last,affected=affected,
        joint_spikes=len(now),point_spikes=len(prior),first_non_apl_difference=diff[0] if diff else None,
        first_possible_difference=first_possible,within_causal_bound=not diff or diff[0][0]>=first_possible,
        point_apl_emissions=sorted((s,x) for s,x in prior if x in ids),
        sources_counters={x:dict(point=sorted(s for s,y in prior if x==y),
                                   spatial=sorted(s for s,y in now if x==y)) for x in sources},
        failed_state_reusable=False,complete=False)
    Path('failure.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print('JOINT_ABORT',json.dumps(result,allow_nan=False))
    c.retina.close()


if __name__=='__main__':
    run()
