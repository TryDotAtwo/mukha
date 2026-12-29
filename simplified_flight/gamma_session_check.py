"""Verify delayed release and the two incoming MBON rows on actual full-session events."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from .cockpit import DT_S
from .local_expression import partition, compare as integrate, chemistry, assign, DELAY
from .pitch_bench import PitchBench
from .pitch_snapshot import compare, read
from .pitch_gamma1_retention_bound import parent,bindings_for
from .retinal_vertical import staged


def bounds():
    # Split after the first altered release at both targets. Stop on
    # the first physical boundary after the predicted spike changes.
    saved=json.loads(Path('reports/gamma1_expression.json').read_text())
    rows=saved['histories']['plus']['targets']
    span=round(PitchBench.dt/DT_S)
    cut=1+max(r['first_release_arrival'] for r in rows)//span
    end=1+max(r['induction_vs_depletion']['first_changed_spike'] for r in rows)//span
    return cut*span,end*span


def load(p):
    return json.loads((p/'session.json').read_text())


def evaluate(a,roles,unit,config,inputs,cut,final,*,erase=False,observations=None):
    h,groups,coeff=config
    times=defaultdict(set)
    voltage=[]
    for folder,meta in inputs:
        for row in meta['segments']:
            if len(inputs)>1 and folder==inputs[0][0] and row['end']>cut:
                continue
            with np.load(folder/row['path'],allow_pickle=False) as z:
                for t,b in z['events']:
                    times[int(b)].add(int(t))
                voltage.append(z['volts'])
    metadata=inputs[-1][1]
    on=metadata['induction']
    if erase and (on or metadata['start']!=cut):
        raise ValueError('erasure is only defined at the passive switch')
    end=metadata['end']
    monitor=np.concatenate(voltage)
    if len(monitor)!=end or final.tick!=end:
        raise ValueError('misaligned clock')
    result=[]
    indices={e:i for i,e in enumerate(sorted(e for row in roles.values() for e in row))}
    checked=0
    for y,pairs in sorted(roles.items()):
        net=np.zeros(end)
        count=0
        emissions={}
        for x,e,n in a.inputs(y):
            w=float(unit[a.lookup[x]])
            if not times[x]:
                continue
            if e not in pairs:
                for t in times[x]:
                    if t+DELAY<end:net[t+DELAY]+=float(n*w)
                continue
            pre,b,k,s=pairs[e]
            if x!=pre: raise ValueError('lookup')
            state=(0.,0.,0.,1.,0.)
            ring=np.zeros(DELAY)
            for t in range(end):
                if erase and t==cut:
                    # Initial releases already in net retain their emission values.
                    state=state[:2]+(0.,)+state[3:]
                cue=int(t in times[x])
                state,out=parent._step(state,t,cue,int(t in times[b]),t<cut or on,groups[k],coeff[k],h)
                ring[t%DELAY]=out
                if observations is not None and cue and t+DELAY>=cut:
                    emissions[t,int(e)]=float(out)
                if cue and t+DELAY<end:
                    net[t+DELAY]+=float(n*w)+(s*w)*(out-1.)
                    if w and n>s and out!=1.: count+=1
            i=indices[e]
            if not np.array_equal(state,final.local[0][i]) or not np.array_equal(ring,final.local[1][:,i]):
                raise ArithmeticError(('terminal local state or delay',on,e,i,state,final.local[0][i]))
            checked+=1
        (stamps,trace),=integrate([net])
        expected=np.asarray([v for v,_ in trace])
        observed=monitor[:,metadata['monitor_ids'].index(y)]
        if not np.array_equal(observed,expected) or stamps!=sorted(times[y]):
            ids=np.flatnonzero(observed!=expected)
            j=int(ids[0]) if len(ids) else 0
            raise ArithmeticError(('target replay',on,y,j,expected[j],observed[j],stamps,sorted(times[y])))
        if observations is not None:
            observations[y]=(emissions,net[cut:],observed[cut:])
        result.append(dict(body=y,spikes=stamps,active_mixed_arrivals=count,voltage_exact=True))
    return dict(induction=on,targets=result,pairs_with_pre=checked)


def main():
    p,r,f=map(Path,('induce','restore','express'))
    before,same,after=map(load,(p,r,f))
    cut,end=bounds()
    ctx=before['context']
    if (ctx!=same['context'] or ctx!=after['context'] or not before['induction'] or
            not same['induction'] or after['induction'] or after['start']!=cut or same['start']!=cut):
        raise ValueError('different start, state or induction policy')
    terminal=compare(p/'end.npz',r/'end.npz')
    traces=[compare(p/z['path'],r/z['path']) for z in same['segments']]
    def state(path):
        return read(path,ctx).pilot.circuit
    start=state(p/'checkpoint.npz')
    on=state(p/'end.npz')
    off=state(f/'end.npz')
    point=sum(map(len,start.pending))
    releases=int(np.count_nonzero(start.local[1]))
    marks=start.local[0][:,2].copy()
    with bindings_for(Path(parent.__file__).parent) as folder:
        config=parent._load_inputs(folder)
    root=Path('resources')
    a,_,_,_=staged(root)
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,ctx['condition'].split('-',1)[1])
    roles=partition(a)
    ordered=sorted((e,row[2]) for entries in roles.values() for e,row in entries.items())
    decay=np.array([config[2][k][2] for e,k in ordered])
    for _ in range(cut,end):
        marks*=decay
    changed=int(np.count_nonzero(on.local[0][:,2]!=marks))
    if not (point and releases and np.any(marks>0) and changed
            and np.array_equal(off.local[0][:,2],marks)):
        raise ArithmeticError(('insensitive or new induction while off',point,releases,changed))
    first=evaluate(a,roles,unit,config,[(p,before)],cut,on)
    second=evaluate(a,roles,unit,config,[(p,before),(f,after)],cut,off)
    summary=dict(graph=ctx['graph'],circuit=ctx['circuit'],profile=ctx['local'],cut=cut,end=end,
         split_point=point,split_local=releases,split_marks=int(np.count_nonzero(start.local[0][:,2])),
         terminal_bytes_equal_fields=terminal,trace_bytes_equal_fields=traces,
         exact_passive_decay=True,changed_marks=changed,
         terminal_release_changes=int(np.count_nonzero(on.local[1]!=off.local[1])),
         branches=[first,second],photons=before['photons'],spikes=before['spikes'],
         applied_heat=False,physiology_validated=False,
         cost=[dict(step_ns=s['step_ns'],total_ns=s['total_ns'],rss_kib=s['peak_rss_kib'],
                    execution=s['eye_execution']['execution']) for s in (before,same,after)])
    Path('gamma-session.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('GAMMA_SESSION',json.dumps(summary,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
