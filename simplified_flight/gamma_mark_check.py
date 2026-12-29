"""Paired passive continuation after an intervention on m only.

Run from a checkout with resources/, origin/{induce,express}/ and erase/.
The historical keep arm already used the identical default no-op.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .gamma_session_check import (assign, bindings_for, bounds, chemistry, DELAY, evaluate,
                                     load, parent, partition, read, staged)


def observations(folder, meta):
    blocks=[]
    t=meta['start']
    for row in meta['segments']:
        # The original keep recording predates per-segment mode switching.
        writing=row['induction'] if 'induction_until' in meta else row.get('induction',meta['induction'])
        if row['start']!=t or writing is not False:
            raise ValueError('discontinuous or writing readout')
        t=row['end']
        with np.load(folder/row['path'],allow_pickle=False) as z:
            blocks.append((z['events'],z['body'],z['vehicle']))
    if t!=meta['end']:
        raise ValueError('truncated readout')
    events,body,vehicle=map(np.concatenate,zip(*blocks))
    return Counter((int(t),int(b)) for t,b in events),body,vehicle


def difference(a,b,cut):
    change=np.flatnonzero(a!=b)
    return dict(first=cut+int(change[0]) if len(change) else None,
                changed_ticks=len(change),max_abs=float(np.max(np.abs(a-b))))


def compare_targets(keep,erase,cut,end):
    (original,g0,v0),(cleared,g1,v1)=keep,erase
    keys=sorted(original.keys() | cleared.keys())
    changes=[(t,e,original.get((t,e),0.),cleared.get((t,e),0.)) for t,e in keys
             if original.get((t,e),0.)!=cleared.get((t,e),0.)]
    incoming=difference(g0,g1,cut)
    voltage=difference(v0,v1,cut)
    if changes:
        t,e,u,v=changes[0]
        if t<cut or incoming['first'] is not None and incoming['first']<t+DELAY:
            raise ArithmeticError('effect on an earlier emission or arrival')
        first=dict(tick=t,edge=e,keep=u,erase=v,due=t+DELAY)
    else:
        first=None
    if voltage['first'] is not None and (incoming['first'] is None or voltage['first']<=incoming['first']):
        raise ArithmeticError('membrane divergence without an earlier changed input')
    return dict(first_changed_release=first,changed_releases=len(changes),
                changed_due_in_window=sum(t+DELAY<end for t,*_ in changes),
                erase_larger=sum(v>u for t,e,u,v in changes),
                max_abs_release_change=max((abs(v-u) for t,e,u,v in changes),default=0.),
                incoming=incoming,voltage_mv=voltage)


def main():
    prefix,keep,erase=map(Path,('origin/induce','origin/express','erase'))
    before,k,e=map(load,(prefix,keep,erase))
    ctx=before['context']
    cut,end=bounds()
    if (not before['induction'] or before['start'] or before['end']!=end
            or not ctx['condition'].startswith('sham-')
            or any(m['context']!=ctx or m['induction'] or (m['start'],m['end'])!=(cut,end)
                   or m['monitor_ids']!=before['monitor_ids'] for m in (k,e))):
        raise ValueError('not matched passive reads')
    op=e['mark_control']
    if (op['operation']!='erase' or op['at_tick']!=cut or op['before']!=k['local_start']
            or k.get('mark_control',{}).get('operation','keep')!='keep'
            or e['local_start']!=dict(k['local_start'],positive_marks=0,max_mark=0.)):
        raise ValueError('intervention')
    start=read(prefix/'checkpoint.npz',ctx).pilot.circuit
    original,ring=start.local
    tagged=original[:,2]>0
    in_flight=int(np.count_nonzero(ring[:,tagged]))
    if (start.tick!=cut or not in_flight or int(tagged.sum())!=op['changed_marks']
            or int(np.count_nonzero(ring))!=k['local_start']['pending']):
        raise ArithmeticError('split did not exercise pending marked pairs')
    with bindings_for(Path(parent.__file__).parent) as folder:
        config=parent._load_inputs(folder)
    root=Path('resources')
    a,_,_,_=staged(root)
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,ctx['condition'].split('-',1)[1])
    roles=partition(a)
    results={}
    samples=[]
    for name,path,meta in [('keep',keep,k),('erase',erase,e)]:
        final=read(path/'end.npz',ctx).pilot.circuit
        if bool(np.any(final.local[0][:,2]))!=(name=='keep'):
            raise ArithmeticError('passive mark')
        capture={}
        rows=evaluate(a,roles,unit,config,[(prefix,before),(path,meta)],cut,final,
                      erase=name=='erase',observations=capture)
        events,body,vehicle=observations(path,meta)
        samples.append((capture,events,body,vehicle,final.local))
        results[name]=dict(replay=rows,spikes=sum(events.values()),photons=meta['photons'],
                     dark_proposals=meta['dark_proposals'],terminal=meta['segments'][-1]['local'],
                     recorded_step_ns=meta['step_ns'],recorded_total_ns=meta['total_ns'],
                     peak_rss_kib=meta['peak_rss_kib'],eye=meta['eye_execution']['execution'])
    (ca,sa,ba,va,la),(cb,sb,bb,vb,lb)=samples
    targets={y:compare_targets(ca[y],cb[y],cut,end) for y in sorted(roles)}
    changed=sorted((sa-sb)+(sb-sa))
    first=min((d['voltage_mv']['first'] for d in targets.values()
               if d['voltage_mv']['first'] is not None),default=end)
    if first==end or changed and changed[0][0]<first:
        raise ArithmeticError('uninformative probe or unexplained prior spike change')
    if not np.array_equal(va[:,-1],vb[:,-1]) or np.any(va[:,-1]!=ctx['heat'][1]):
        raise ValueError('temperature')
    ids=set(k['motor_ids'])
    out=dict(graph=ctx['graph'],pairs=ctx['pairs'],cells=ctx['size'],graded=ctx['graded'],
        profile=ctx['local'],condition=ctx['condition'],tilt_deg=ctx['tilt_deg'],
        cut=cut,end=end,dt_s=ctx['dt_s'],mark_operation=op,pending_tagged=in_flight,
        pending_point=sum(map(len,start.pending)),results=results,targets=targets,
        first_changed_event=list(changed[0]) if changed else None,
        changed_event_count=sum(((sa-sb)+(sb-sa)).values()),
        changed_bodies=sorted({b for t,b in changed}),motor_changes=sorted({b for t,b in changed if b in ids}),
        local_state_changed_pairs=dict(zip(('x','c','m','r','drive'),
                                      map(int,(la[0]!=lb[0]).sum(axis=0)))),
        terminal_release_slots_changed=int(np.count_nonzero(la[1]!=lb[1])),
        max_body_deltas=dict(zip(e['body_fields'],map(float,np.max(np.abs(bb-ba),axis=0)))),
        vehicle_exact=bool(np.array_equal(va,vb)),no_heat=True,physiology_validated=False,
        acquired_control_tested=False)
    Path('gamma-mark.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print('MARK_CONTROL',json.dumps(out,allow_nan=False))


if __name__=='__main__':
    main()
