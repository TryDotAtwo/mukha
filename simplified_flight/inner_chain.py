"""Bound and replay every original R8y -> Mi15 -> MeTu3c feedforward pair.

The false-color RGB average, input gain and chemical profile are carried
over from the two-body assay. Only these conditional hypotheses use them.
"""
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .flight_vision import _RGB_COEFFICIENTS
from .lamina_ort import LaminaOrt
from .mi15_metu_replay import DT, TAU, DELAY, REST, THRESHOLD
from .r8_er2_structural import PRE_TYPES
from .r8_panel_vision import PANEL_GAIN_MV
from .resident_r8_panel_check import GRADED_PARAMETERS
from .retinal_vertical import ARMS, GRAPH_ID, TOLERANCE, published
from .thermal_recruitment_boundary import REFRACTORY
from .inner_visibility import route

A=math.exp(-DT/TAU)


def quiet_cap(pairs,release,profile):
    """Above-rest ceiling, with initially resting targets and tonic compensation.

    Bound maximum release per source. Delay and both nonnegative convex
    filters preserve each ceiling. Sum actual contacts even at convergence.
    """
    rate=profile['max_rate_per_contact_ms']
    span=profile['chloride_mv']-REST
    if span<=0 or rate<=0:
        raise ValueError('positive compensated conductance expected')
    total=Counter()
    active=Counter()
    for pre,post,_,n in pairs:
        limit=release[pre]
        if not .5<=limit<=1:
            raise ValueError('invalid tonic or saturated release')
        total[post]+=n
        active[post]+=n*limit
    cap={}
    gain_free={}
    for b,n in total.items():
        h=-math.expm1(-DT*rate*active[b])
        h0=-math.expm1(-DT*rate*n*.5)
        cap[b]=span*(h-h0)/(1.-A*(1.-h))
        # Arbitrary *common* positive gain on this stage, fixed relative
        # contact strengths. Concavity of h(x)=1-exp(-x).
        gain_free[b]=span*(1.-.5*n/active[b])
    return cap,gain_free


def chain(a):
    types=[row[0] for row in PRE_TYPES[:3]]
    layers=[{x for x,t in a.kind.items() if t==types[0]}]
    stages=[]
    for family in types[1:]:
        pairs=[(x,y,e,n) for y,t in a.kind.items() if t==family
               for x,e,n in a.inputs(y) if x in layers[-1]]
        layers.append({y for _,y,e,n in pairs})
        stages.append(pairs)
    if any(not layer for layer in layers) or sum(map(len,layers))!=len(set.union(*layers)):
        raise ValueError('the feedforward layers must be nonempty and distinct')
    return types,layers,stages


def bounds(layers,stages):
    profiles=GRADED_PARAMETERS
    first,_=quiet_cap(stages[0],dict.fromkeys(layers[0],1.),profiles)
    release={k:.5+.5*math.tanh(.5*A*v/profiles['rise_mv']) for k,v in first.items()}
    second,free=quiet_cap(stages[1],release,profiles)
    return first,second,free


def replay(bank):
    # All sources without a mapped camera ray stay at their resting baseline.
    # Concatenate disjoint trial copies to preserve the native callback order.
    ids,pre,post,count,span,drive=bank
    n=len(ids)
    batch,frames,width=drive.shape
    base=np.arange(batch)[:,None]*n
    spread=lambda idx: (idx[None,:]+base).ravel()
    syn=LaminaOrt(spread(pre),spread(post),np.tile(count,batch),
        dt_ms=DT,delay_ticks=DELAY,baseline_pre_mv=REST,release_midpoint_mv=REST,
        **GRADED_PARAMETERS)
    src,tgt=syn.source_indices,syn.target_indices
    voltage=np.full((batch,n),REST)
    v=voltage.ravel()
    ready=np.zeros(len(v),dtype=np.int64)
    fired=np.zeros(len(v),dtype=np.int64)
    peak=voltage.copy()
    trough=voltage.copy()
    tonic=syn.baseline_delta_mv(v[tgt])
    records=np.empty((batch,frames,n))
    first=np.full((batch,n),-1,np.int64)
    for t in range(frames*span):
        # Exact resident phase convention. Check threshold before new
        # kicks. Sample both graded stages before applying either current.
        v[:]=REST+A*(v-REST)
        allowed=t>=ready
        spikes=(v>THRESHOLD)&allowed
        voltage[:,:width]+=drive[:,t//span]*allowed.reshape(batch,n)[:,:width]
        change=syn.advance(t,v[src],v[tgt])-tonic
        v[tgt]+=change*allowed[tgt]
        fired+=spikes
        v[spikes]=REST
        ready[spikes]=t+REFRACTORY
        np.maximum(peak,voltage,out=peak)
        np.minimum(trough,voltage,out=trough)
        changed=(abs(voltage-REST)>TOLERANCE)&(first<0)
        first[changed]=t
        if (t+1)%span==0:
            records[:,t//span]=voltage
    return dict(peak=peak,trough=trough,voltage=records,first=first,spikes=fired.reshape(batch,n))


def separate(state):
    # All combinations of head poses at the same final observation.
    lo=state.min(0)
    hi=state.max(0)
    # Tolerance belongs to each operand independently.
    above=lambda i,j: lo[i]-TOLERANCE>hi[j]+TOLERANCE
    return (above(1,2)|above(2,1)),((above(1,0)&above(0,2))|(above(2,0)&above(0,1)))


def run(root,output):
    a,_,_,_=published(root)
    types,layers,stages=chain(a)
    caps=bounds(layers,stages)
    ids=sorted(layers[0])+sorted(layers[1])+sorted(layers[2])
    pos={b:i for i,b in enumerate(ids)}
    pairs=stages[0]+stages[1]
    pre=np.array([pos[b] for b,y,e,n in pairs])
    post=np.array([pos[y] for b,y,e,n in pairs])
    contacts=np.array([n for b,y,e,n in pairs])
    path,=Path('recorded').rglob('inner.npz')
    with np.load(path,allow_pickle=False) as f:
        who=f['body']
        lit=f['radiance']
        ticks=f['tick']
        poses=f['poses'].tolist()
        if tuple(f['arm'])!=ARMS or len(np.unique(who))!=len(who):
            raise ValueError('inner movie order')
        if not all(a.kind[int(b)]==t or (not a.kind[int(b)] and t=='(untyped)')
                   for b,t in zip(who,f['family'],strict=True)):
            raise ValueError('pinned anatomy and assigned receptors differ')
    if not np.all(np.diff(ticks)==ticks[1]-ticks[0]) or ticks[1]<=ticks[0]:
        raise ValueError('nonuniform exposures')
    idx=[i for i,b in enumerate(who) if int(b) in layers[0]]
    lit_ids=[int(who[i]) for i in idx]
    _,structural=route(a,set(lit_ids))
    value=lit[:,:,:,idx]@np.array(_RGB_COEFFICIENTS)
    drive=np.zeros((*value.shape[:3],len(layers[0])))
    neutral=value[poses.index('original'),0,0]
    drive[:,:,:,[pos[b] for b in lit_ids]]=(value-neutral)*PANEL_GAIN_MV
    runs=len(poses)*len(ARMS)
    bank=(ids,pre,post,contacts,int(ticks[1]-ticks[0]),drive.reshape(runs,len(ticks),-1))
    out=replay(bank)
    final=out['voltage'][:,-1].reshape(len(poses),len(ARMS),-1)
    if not np.all(final[poses.index('original'),0]==REST):
        raise ValueError('nonzero matched neutral response')
    sep,ordered=separate(final)
    data={}
    arrays={'body':np.array(ids),'camera_bodies':np.array(lit_ids),'poses':np.array(poses),
            'arm':np.array(ARMS),'ticks':ticks,'threshold_mv':THRESHOLD,'edges':np.array(pairs),
            'separated':sep,'ordered':ordered,**out}
    for i,(family,layer) in enumerate(zip(types,layers,strict=True)):
        columns=np.array([pos[b] for b in sorted(layer)])
        high=out['peak'][:,columns].max(0)-REST
        events=out['spikes'][:,columns]
        ft=out['first'][:,columns]
        row=dict(cells=len(layer),spikes=int(events.sum()),ever_spiked=int((events.sum(0)>0).sum()),
                 max_rise_mv=float(high.max()),min_delta_mv=float(out['trough'][:,columns].min()-REST),
                 separated=int(sep[columns].sum()),ordered=int(ordered[columns].sum()),
                 earliest_change=int(ft[ft>=0].min()) if (ft>=0).any() else None,
                 max_endpoint_difference_mv=float(abs(final[:,1,columns]-final[:,2,columns]).max()))
        if i:
            cap=np.array([caps[i-1][b] for b in sorted(layer)])
            if np.any(high>cap+TOLERANCE):
                raise ArithmeticError(('ceiling violation',family))
            arrays[family+'_cap_mv']=cap
            row.update(active_pairs=len(stages[i-1]),contacts=sum(x[3] for x in stages[i-1]),
                       upper_all_release_mv=float(cap.max()),unexcluded_by_bound=int((cap>THRESHOLD-REST).sum()))
        if i==2:
            top=np.array([caps[2][b] for b in sorted(layer)])
            arrays[family+'_second_gain_free_mv']=top
            row.update(any_common_second_gain_cap_mv=float(top.max()),
                       any_common_second_gain_unexcluded=int((top>THRESHOLD-REST).sum()))
        data[family]=row
        print('MI_CHAIN',family,json.dumps(row),flush=True)
    result=dict(graph=GRAPH_ID,mode='regional, feedforward only, one movie per pose',
                controls=dict(zero_at_held_original=True,eye_poses=poses,arms=ARMS),
                input_count=len(lit_ids),full_chain=structural,rows=data,dt_ms=DT,
                profile=GRADED_PARAMETERS,drive_mv=PANEL_GAIN_MV,rest_mv=REST,threshold_mv=THRESHOLD,
                gain_scope='single common rate change at second stage, first stage fixed',
                tolerance_mv=TOLERANCE,induction=False)
    output.mkdir(exist_ok=True)
    (output/'mi_chain.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'mi_chain.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
