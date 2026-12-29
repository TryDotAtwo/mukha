"""Joint integration, passive continuation and archived point-APL comparison."""
from io import BytesIO
from pathlib import Path
import json
import numpy as np

from .gamma_session_check import bounds,load
from .pitch_snapshot import read, compare
from .retinal_vertical import staged
from .thermal_escape_replay import DELAY,REST
from .vertical_archives import read_archive
from .live_gamma1 import GROUPS, H


PARENT=('https://github.com/TryDotAtwo/mukha/releases/download/local-session-20261229/local-session.zip',
        '3a6fa6eb6feda54039b213ec784bd75ad0115cad612f1789568490776fae7518')


def observations(meta,read_trace,**interval):
    rows=[]
    for s in meta['segments']:
        if s['end']<=interval['end']:
            with np.load(read_trace(s['path']),allow_pickle=False) as z:
                rows.append(z['events'])
    q=np.concatenate(rows)
    if len(set(map(tuple,q.tolist())))!=len(q):
        raise ValueError('duplicate spike')
    return q


def run():
    p=Path('combined')
    r=Path('continued')
    full,tail=load(p),load(r)
    ctx=full['context']
    cut,end=bounds()
    if (tail['context']!=ctx or tail['start']!=cut or tail['end']!=end or full['end']!=end
            or full['induction_until']!=cut or not ctx['spatial_apl'] or tail['induction']
            or any(y['induction']!=(y['start']<cut) for y in full['segments'])
            or any(y['induction'] for y in tail['segments'])):
        raise ValueError('clock, local profile or induction mismatch')
    fields=compare(p/'end.npz',r/'end.npz')
    traces=[compare(p/s['path'],r/s['path']) for s in tail['segments']]
    a=read(p/'checkpoint.npz',ctx).pilot.circuit
    b=read(r/'end.npz',ctx).pilot.circuit
    if (a.tick,b.tick)!=(cut,end):
        raise ValueError('state clock')
    point=sum(map(len,a.pending))
    local=int(np.count_nonzero(a.local[1]))
    apl=[int(np.count_nonzero(q)) for v,g,q in a.apl]
    marks=a.local[0][:,2].copy()
    if not (point and local and apl and all(apl) and np.any(marks>0)):
        raise ValueError(('inactive checkpoint',point,local,apl,float(marks.max())))
    tms=set(GROUPS[:,2])
    if len(tms)!=1:
        raise ValueError('use matched recovery factors per group')
    import math
    decay=math.exp(-H/tms.pop())
    for _ in range(cut,end):marks*=decay
    if not np.array_equal(marks,b.local[0][:,2]):
        raise ArithmeticError('new induction during inference')
    anatomy,_,_,_=staged(Path('resources'))
    with np.load('parent/apl.npz',allow_pickle=False) as mapping:
        indices=mapping['apl_graph_indices']
        inputs=mapping['edge_pre'][np.isin(mapping['edge_post'],indices)]
    ids=set(map(int,anatomy.ids[indices]))
    if (ids!=set(ctx['apl']['ids']) or any(np.any(s.v[indices]!=REST) or
            np.any(s.g[indices]) or np.any(s.ready[indices]) for s in (a,b))):
        raise ValueError('arbor still running as a point')
    full_events=observations(full,lambda name:p/name,end=end)
    if np.isin(full_events[:,1],list(ids)).any():
        raise ValueError('point APL emission')
    with read_archive(PARENT) as z:
        folder='gamma1-session/'
        old=json.loads(z.read(folder+'induce/session.json'))
        back=json.loads(z.read(folder+'express/session.json'))
        ignore={'circuit','graded','apl','spatial_apl'}
        common=lambda c:{k:v for k,v in c.items() if k not in ignore}
        if (common(old['context'])!=common(ctx) or old['context']!=back['context'] or
               not old['induction'] or back['induction'] or back['start']!=cut or back['end']!=end):
            raise ValueError('unmatched source')
        base=np.concatenate([observations(old,lambda n:BytesIO(z.read(folder+'induce/'+n)),end=cut),
                            observations(back,lambda n:BytesIO(z.read(folder+'express/'+n)),end=end)])
    prior=set(map(tuple,base.tolist()))
    new=set(map(tuple,full_events.tolist()))
    prior_apl=sorted((t,x) for t,x in prior if x in ids)
    diff=sorted((t,x) for t,x in prior^new if x not in ids)
    incoming=set(map(int,anatomy.ids[inputs]))-ids
    first=min((t for t,x in prior|new if x in incoming),default=None)
    earliest=first+2*(DELAY+1) if first is not None else None
    if diff and (earliest is None or diff[0][0]<earliest):
        raise ArithmeticError(('non-APL difference before two deliveries',diff[0],earliest))
    monitors=set(ctx['local']['targets'])|set(ctx['local']['teachers'])|set(full['motor_ids'])
    changed=sorted((t,x) for t,x in diff if x in monitors)
    result=dict(graph=ctx['graph'],size=ctx['size'],pairs=ctx['pairs'],circuit=ctx['circuit'],
        local_profile=ctx['local'],spatial=ctx['apl'],phase_change=cut,end=end,
        pending=dict(point=point,release=local,arbors=apl),mark_count=int(np.count_nonzero(marks)),
        passive_exact=True,terminal_byte_matching_fields=fields,trace_byte_matching_fields=traces,
        photons=full['photons'],induction_off_photons=tail['photons'],reference=PARENT,
        old_spikes=len(prior),new_spikes=len(new),old_apl=len(prior_apl),new_apl=0,
        earliest_permitted=earliest,non_apl_event_changes=len(diff),first_change=diff[0] if diff else None,
        first_monitored_change=changed[0] if changed else None,spikes_by_id={
          x:dict(point=[t for t,bid in sorted(prior) if bid==x],
                 spatial=[t for t,bid in sorted(new) if bid==x]) for x in sorted(monitors)
          if any(bid==x for t,bid in prior|new)},physiology_validated=False)
    Path('combined.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('JOINT_SESSION',json.dumps(result,allow_nan=False))


if __name__=='__main__':
    run()
