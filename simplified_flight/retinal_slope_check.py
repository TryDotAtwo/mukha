"""Exercise a dimensional diagnostic only after an authenticated supported prefix."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import math
import sys

import numpy as np

from reference.absorbed_photons import membrane,CAPACITANCE_UF_CM2,AREA_FACTOR
from .gamma_session_check import load
from .live_signed_point import projected_identity
from .molecular_session import SLOPE_PROFILE
from .pitch_snapshot import save,read,compare
from .pitch_response import assign
from .point_frontier import chemistry
from .retinal_vertical import staged
from .thermal_escape_replay import B,DELAY,TAU_M_MS
from .vertical_archives import fetch


PARENT=('https://github.com/TryDotAtwo/mukha/releases/download/joint-prefix-20261229/joint-prefix.zip',
        '406bbe527979b99fc1429fe64198f64b0bd0cc99bd43f8d6610bf5b281ba720e')
ROOT=Path('parent')


def lift():
    """This archived run enforces zero net receptor drive up to its valid snapshot.

    The old _prepare rejected a nonzero inbox or old trace on *every* step.
    Therefore the projected trace would also be zero by induction from rest.
    Delayed emissions in flight are unchanged. No general snapshot override.
    """
    fetch(PARENT,['combined-abort/'+p for p in (
           'prefix/combined/checkpoint.npz','failure.json','partial.npz')],ROOT)
    failure=json.loads((ROOT/'failure.json').read_text())
    ctx=failure['context']
    state=read(ROOT/'checkpoint.npz',ctx)
    c=state.pilot.circuit
    if ('retinal_current' in ctx or c.identity!=ctx['circuit'] or c.tick!=failure['checkpoint']
        or c.tick>failure['first_failure_tick'] or not ctx['spatial_apl'] or c.local is None):
        raise ValueError('expected the active guarded prefix')
    new=projected_identity(c.identity,SLOPE_PROFILE)
    resident=replace(state.pilot.parent,circuit=replace(c,identity=new))
    pilot=replace(state.pilot,parent=resident)
    save(ROOT/'lifted.npz',dict(ctx,circuit=new,retinal_current=list(SLOPE_PROFILE)),replace(state,pilot=pilot))
    step=ctx['vehicle_ticks']
    cut=(1+(failure['first_failure_tick']+1)//step)*step
    if not c.tick<cut<failure['requested_end']:
        raise ValueError('no exposure after input at the split')
    (ROOT/'window').write_text(f"{cut} {failure['requested_end']}\n")


def check():
    q=json.loads((ROOT/'failure.json').read_text())
    lo=q['checkpoint']
    cut,end=map(int,(ROOT/'window').read_text().split())
    p,r=Path('projected'),Path('restored')
    whole,again=load(p),load(r)
    ctx=whole['context']
    if (ctx!=again['context'] or whole['start']!=lo or again['start']!=cut or
            whole['end']!=end or again['end']!=end or whole['induction'] or again['induction']
            or ctx['retinal_current']!=list(SLOPE_PROFILE)):
        raise ValueError('profile, mode or clock')
    fields=compare(p/'end.npz',r/'end.npz')
    suffix=[compare(p/row['path'],r/row['path']) for row in again['segments']]
    parent=read(ROOT/'checkpoint.npz',q['context']).pilot.circuit
    lifted=read(ROOT/'lifted.npz',ctx).pilot.circuit
    active=read(p/'checkpoint.npz',ctx).pilot.circuit
    terminal=read(r/'end.npz',ctx).pilot.circuit
    if (active.tick!=cut or parent.tick!=lo or terminal.tick!=end or
            not np.array_equal(parent.g,lifted.g)):
        raise ValueError('wrong continuation')
    data=defaultdict(list)
    for row in whole['segments']:
        with np.load(p/row['path'],allow_pickle=False) as z:
            for k in z.files:data[k].append(z[k])
    data={k:np.concatenate(v) for k,v in data.items()}
    event=data['events']
    failure=q['first_failure_tick']
    mismatch={}
    with np.load(ROOT/'partial.npz',allow_pickle=False) as partial:
        for field in ('events','volts','body','vehicle'):
            a,b=partial[field],data[field]
            if field=='events': b=b[b[:,0]<failure]
            else:b=b[:len(a)]
            if a.shape!=b.shape or a.dtype!=b.dtype:
                raise ValueError(('earlier schema',field,a.dtype,a.shape,b.dtype,b.shape))
            if a.tobytes()!=b.tobytes():
                raw=np.frombuffer(a.tobytes(),np.uint8)!=np.frombuffer(b.tobytes(),np.uint8)
                i,j=map(int,np.unravel_index(int(np.flatnonzero(raw)[0])//a.dtype.itemsize,a.shape))
                mismatch[field]=dict(row=i,column=j,old=a[i,j].item(),new=b[i,j].item(),
                     old_clock=a[i,0].item(),new_clock=b[i,0].item(),rows=len(a),
                     different_numbers=int(np.count_nonzero(a!=b)),max_abs=np.abs(a-b).max(axis=0).tolist())
                print('PRIOR_DIFFERENCE',field,mismatch[field],flush=True)
    if set(mismatch)&{'events','volts'}:raise ArithmeticError('earlier neural disagreement')
    root=Path('resources')
    anat,_,_,_=staged(root)
    spec,labels,lock=chemistry(anat,root)
    units,_=assign(anat,root,spec,labels,lock,ctx['condition'].split('-',1)[1])
    rid=whole['receptor_ids']
    rows=[anat.lookup[y] for y in rid]
    if np.any(parent.g[rows]):raise ValueError('old receptor trace')
    trains=defaultdict(list)
    for s,ids in enumerate(parent.pending):
        t=lo-1-((lo-1-s)%DELAY)
        for i in ids:trains[int(anat.ids[i])].append(t)
    for t,b in event:trains[int(b)].append(int(t))
    arrival=np.zeros_like(data['retinal_density_uA_cm2'])
    sources=[]
    for j,y in enumerate(rid):
        for x,e,n in anat.inputs(y):
            u=float(units[anat.lookup[x]])
            if not u or (anat.kind[x]=='L2' and labels[anat.lookup[x]]=='acetylcholine'):
                continue
            for t in trains.get(x,()):
                k=t+DELAY
                if lo<=k<end:
                    arrival[k-lo,j]+=n*u
                    sources.append([k,x,anat.kind[x],y,int(e),n,u])
    sources.sort()
    first=[(x,y,e,n) for k,x,_,y,e,n,_ in sources if k==failure]
    expected=sorted((s['pre'],o['post'],s['edge'],s['contacts']) for o in q['affected'] for s in o['sources'])
    if not expected or sorted(first)!=expected or np.any(arrival[:failure-lo]):
        raise ValueError('different first arrival')
    g=np.zeros(len(rid))
    for k,net in enumerate(arrival):
        if not np.array_equal((CAPACITANCE_UF_CM2/TAU_M_MS)*g,data['retinal_density_uA_cm2'][k]):
            raise ArithmeticError(('wrong delivered current',lo+k))
        g=B*g+net
        if lo+k+1 in (cut,end):
            state=active if lo+k+1==cut else terminal
            if not np.array_equal(g,state.g[rows]): raise ArithmeticError(('wrong snapshot drive',state.tick))
    measurements=[]
    for session,tick in ((whole,failure+1),(again,cut)):
        if not session['first_synaptic']:raise ValueError('empty membrane test')
        for item in session['first_synaptic']:
            j=item['position']
            v=item['state']
            params=dict(tonic=item['tonic'])
            out=membrane(v,item['opened'],item['density'],**params)
            baseline=membrane(v,item['opened'],**params)
            if (item['tick']!=tick or item['density']!=data['retinal_density_uA_cm2'][tick-lo,j]
                    or list(out)!=item['after'] or out[0]==baseline[0]):
                raise ArithmeticError(('membrane current at first active sample',item,out))
            measurements.append(dict(tick=tick,post=rid[j],current_pA=item['density']*AREA_FACTOR,
                delta_mV=out[0]-baseline[0],executor=session['eye_execution']['execution']))
    tm,=set(group[2] for group in ctx['local']['parameters'])
    decay=math.exp(-ctx['dt_s']/tm)
    marks=parent.local[0][:,2].copy()
    for _ in range(lo,end):marks*=decay
    if not np.array_equal(marks,terminal.local[0][:,2]):raise ArithmeticError('new induction')
    result=dict(parent=PARENT,context=ctx,start=lo,cut=cut,end=end,phase='conditional_passive_continuation',
        active_checkpoint_receptors=int(np.count_nonzero(active.g[rows])),
        nonzero_drive_samples=int(np.count_nonzero(data['retinal_density_uA_cm2'])),
        first_arrival=failure,arrivals=sources,membrane=measurements,
        matched_before_abort=not mismatch,prior_difference=mismatch,passive_exact=True,trace_fields=suffix,terminal_fields=fields,
        point_at_restart=sum(map(len,active.pending)),
        local_at_restart=int(np.count_nonzero(active.local[1])),
        arbors_at_restart=[int(np.count_nonzero(f[2])) for f in active.apl],
        photons=whole['photons'],events=len(event),restored_events=again['spikes'],
        monitored_events={str(b):event[event[:,1]==b,0].tolist() for b in whole['monitor_ids']
                          if b in event[:,1]},physiology_validated=False,
        scope='current slope only, no measured Lawf2 receptor transfer')
    if not min(result['active_checkpoint_receptors'],result['point_at_restart'],
               result['local_at_restart'],*result['arbors_at_restart']):raise ValueError('inactive split')
    Path('slope.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('SLOPE',json.dumps(result,allow_nan=False))
    if mismatch:
        raise ArithmeticError('separate prior branch comparison failed. Internal restart and current measurements retained')


if __name__=='__main__':
    {'lift':lift,'check':check}[sys.argv[1]]()
