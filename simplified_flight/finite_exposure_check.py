"""Two physical steps at a finite pulse boundary on the actual molecular command."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from .flight_reinforcement import VP2, AristaTonicProbe
from .gamma_session_check import load
from .pitch_snapshot import read,compare
from .teacher_inputs import layout
from .thermal_escape_replay import A,B,C,REST,RESET,DELAY,REFRACTORY,THRESHOLD,GRAPH
from .signed_heat_pulse import BASE,WARM


def rows(top,ctx,lo,hi,want_body):
    ids,ptr,src,w,_,gain=top
    if (ctx['graph']!=GRAPH or ctx['condition'].split('-',1)[1]!='no_current'
            or ctx['spatial_apl'] or not lo.tick<hi):
        raise ValueError('requires the original signed point profile')
    probe=AristaTonicProbe(ids,allocation='per_arista')
    def predict(events,temp):
        times=defaultdict(set)
        for t,b in events:
            if lo.tick<=t<hi:
                times[int(t)].add(int(b))
        index,kick=probe.project(lo.tick,temp,1)
        result=[]
        for i,inc in zip(index,kick,strict=True):
            v,g,ready=lo.v[i],lo.g[i],int(lo.ready[i])
            edges={int(k):(int(ids[k]),float(n*gain[k])) for k,n in
                   zip(src[ptr[i]:ptr[i+1]],w[ptr[i]:ptr[i+1]],strict=True)}
            for t in range(lo.tick,hi):
                if t<ready:
                    continue
                inbox=0.
                if t<lo.tick+DELAY:
                    for k in lo.pending[t%DELAY]:
                        if k in edges:inbox+=edges[k][1]
                else:
                    for b,u in edges.values():
                        if b in times[t-DELAY]:inbox+=u
                v=REST+A*(v-REST)+C*g
                fired=v>THRESHOLD
                if fired!=(int(ids[i]) in times[t]):
                    raise ArithmeticError(('VP2 event',int(ids[i]),t))
                if fired:
                    v,g,ready=RESET,0.,t+REFRACTORY
                else:
                    v+=inc
                    g=B*g+inbox
            result.append((v,g,ready))
        y=np.asarray(result)
        if want_body is not None:
            observed=np.column_stack([want_body.v[index],want_body.g[index],want_body.ready[index]])
            if not np.array_equal(y,observed):
                raise ArithmeticError(('VP2 terminal mismatch',np.max(abs(y-observed),axis=0)))
        return y[:,0]
    return predict


def trace(folder,meta,start,stop):
    seg,=[r for r in meta['segments'] if r['start']==start and r['end']==stop]
    with np.load(folder/seg['path'],allow_pickle=False) as a:
        return a['vehicle'],a['events']


def local_contrast(top,p,a,hot,sham,cut):
    """The local recurrence sees only its own selected pre/teacher events."""
    from types import SimpleNamespace
    from .local_expression import partition
    from .thermal_escape_replay import DELAY
    ids,ptr,src,weights,kinds,_=top
    membership=partition(SimpleNamespace(ids=ids,ptr=ptr,src=src,weights=weights))
    pairs=[(pre,teacher) for g in membership.values() for pre,teacher,_,_ in g.values()]
    def stamp(rows):
        return {(int(t),int(b)) for t,b in rows}
    direct,control=map(stamp,(hot,sham))
    if (len(direct)!=len(hot) or len(control)!=len(sham) or not p['induction']
            or not a['induction'] or a['context']['local']!=p['context']['local']
            or len(pairs)!=a['context']['local']['pairs']):
        raise ValueError('different contact rules or nonbinary inputs')
    changed={b for t,b in direct^control}
    affected=sum(bool({pre,teacher}&changed) for pre,teacher in pairs)
    by_id={int(i):kinds[j] for j,i in enumerate(ids) if int(i) in changed}
    return dict(pulse_only=sorted(direct-control),sham_only=sorted(control-direct),
                sources=by_id,pairs=len(pairs),changed_inputs=affected,
                local_state_equal_by_recurrence=affected==0,
                first_possible_point_arrival=min((t+DELAY for t,b in direct^control),default=None),
                induction_end_exclusive=cut)


def check(example,parent,resources):
    whole=example/'continuous'
    split=example/'restored'
    p,a,b=map(load,(parent,whole,split))
    ctx=a['context']
    plan=ctx['heat']['plan']
    begin,cut=plan['first_tick'],plan['stop_tick']
    stride=ctx['vehicle_ticks']
    end=cut+stride
    if (plan['arm']!='pulse' or cut!=begin+stride or b['context']!=ctx or
            a['start']!=begin or b['start']!=cut or a['end']!=b['end'] or a['end']!=end or
            p['context']['condition']!='sham-no_current' or not a['fork_sham'] or b['fork_sham']):
        raise ValueError('expected one complete active and one passive step')
    x=read(parent/'checkpoint.npz',p['context']).pilot.circuit
    y=read(whole/'checkpoint.npz',ctx).pilot.circuit
    z=read(whole/'end.npz',ctx).pilot.circuit
    if (x.tick,y.tick,z.tick)!=(begin,cut,end):
        raise ValueError('circuit clocks')
    t1=compare(whole/'end.npz',split/'end.npz')
    t2=compare(whole/b['segments'][0]['path'],split/b['segments'][0]['path'])
    hot,hot_events=trace(whole,a,begin,cut)
    cold,cold_events=trace(whole,a,cut,end)
    sham,sham_events=trace(parent,p,begin,cut)
    if (hot.shape!=(1,8) or cold.shape!=hot.shape or
            hot[0,[4,6,7]].tolist()!=[WARM,1.,1.] or cold[0,[4,6,7]].tolist()!=[BASE,0.,0.]
            or sham[0,4]!=BASE or cold[0,5]!=hot[0,2]):
        raise ValueError('temperature, induction or physical continuity')
    pars=np.asarray(ctx['local']['parameters'])
    if not np.all(pars[:,2]==pars[0,2]):
        raise ValueError('the fixture requires one passive time constant')
    import math
    decay=math.exp(-ctx['dt_s']/pars[0,2])
    def passive(q):
        m=q.local[0][:,2].copy()
        for _ in range(stride):m*=decay
        return m
    added=y.local[0][:,2]-passive(x)
    if (not np.any(added>0) or np.any(added<0) or not np.any(y.local[1])
            or not any(map(len,y.pending)) or not np.array_equal(z.local[0][:,2],passive(y))):
        raise ArithmeticError('insensitive writing, inactive queues or incorrect passive evolution')
    top=layout(resources/'graph.zip')
    warm=rows(top,ctx,x,cut,y)(hot_events,WARM)
    base=rows(top,ctx,x,cut,None)(sham_events,BASE)
    tail=rows(top,ctx,y,end,z)(cold_events,BASE)
    if np.array_equal(warm,base):
        raise ArithmeticError('no sensory effect')
    return dict(pulse_contrast=local_contrast(top,p,a,hot_events,sham_events,cut),graph=ctx['graph'],profile=ctx['local']['profile'],program=plan,
        cut=cut,end=end,terminal_byte_equal_fields=t1,passive_trace_byte_equal_fields=t2,
        positive_additions=int(np.sum(added>0)),positive_marks_at_cut=int(np.sum(y.local[0][:,2]>0)),
        point_pending=sum(map(len,y.pending)),release_pending=int(np.count_nonzero(y.local[1])),
        passive_marks_exact=True,thermal_inputs=[float(hot[0,4]),float(cold[0,4])],
        vp2_ids=[b for i,b,side in VP2],replayed_sham_cut_mV=base.tolist(),
        measured_warm_cut_mV=warm.tolist(),measured_ambient_end_mV=tail.tolist(),
        delta_mV=(warm-base).tolist(),step_wall_ns=[a['step_ns'],b['step_ns']],
        setup_wall_ns=[a['setup_ns'],b['setup_ns']],total_wall_ns=[a['total_ns'],b['total_ns']],
        training_demonstrated=False,tissue_temperature_validated=False)


if __name__=='__main__':
    print(json.dumps(check(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
