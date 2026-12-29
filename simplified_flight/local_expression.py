"""Conditional expression test at every target in the original gamma1 partition.

Preserve the archived point weights, selection fractions, signs and delays.
Replay only the affected incoming rows. A first MBON spike difference is
the boundary of any causal claim about a live network on the same prefix.
"""
from collections import defaultdict,Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from remote_work.hige_order_20261106.male_cns_artificial_profile_20261122 import PAIRS_SHA
from .pitch_gamma1_retention_bound import parent,bindings_for
from .learning_gate import DELAY_NS,MODEL_TICK_NS
from .afferent_access import (GRAPH_ID,SUSTAINED,DT_MS,A,B,C,DELAY,REFRACTORY,THRESHOLD,
    REST,Topology,FlightVision,published,chemistry,assign,histories)
from .thermal_escape_replay import RESET

PAIR_URL='https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/resolve/3d1adb736964d39fa3ff6536ed1ab37f20779988/remote_work/hige_order_20261106/kaggle_apl_full_partial_partition_preflight_20261122_output/v1/selected_pairs.npz'


def partition(a):
    with urlopen(PAIR_URL,timeout=90) as src:
        raw=src.read()
    if sha256(raw).hexdigest()!=PAIRS_SHA:
        raise ValueError('different local contact partition')
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        e,pre,post,teacher,groups,S,N=(f[k] for k in
            ('edge_ids','pre','post','teacher','group_ids','selected_contacts','total_contacts'))
    if (np.any(e[1:]<=e[:-1]) or np.any(S<=0) or np.any(S>N) or
            not np.array_equal(pre,a.src[e]) or not np.array_equal(N,a.weights[e]) or
            not np.array_equal(post,np.searchsorted(a.ptr[1:],e,side='right'))):
        raise ValueError('edge, contact count or endpoint mismatch')
    roles=defaultdict(dict)
    for j,y,x,b,k,s in zip(e,post,pre,teacher,groups,S,strict=True):
        roles[int(a.ids[y])][int(j)]=(int(a.ids[x]),int(a.ids[b]),int(k),int(s))
    return roles


def trace_bound(h,parameters):
    """Real arithmetic with any common binary prehistory, even unequal initial resource."""
    if Fraction(str(h))*10**9!=MODEL_TICK_NS or DELAY_NS%MODEL_TICK_NS:
        raise ValueError('probe clock')
    n=DELAY_NS//MODEL_TICK_NS-1
    step=Fraction(str(h))
    tx,tc,tm,tr,u,eta,gain=map(lambda x:Fraction(str(x)),parameters)
    if not (0<tr<=tm and 0<u<=1 and min(tx,tc,eta,gain)>0):
        raise ValueError('requires a recovering resource no slower than the mark')
    M=(1+tx/step)*(gain/step)*tm*eta
    # Every positive partial sum of the exponential series is a lower
    # bound on e. Here e > 8/3 suffices, with the last partial period dropped.
    cycles=n*step//tm
    limit=max(1,M)*Fraction(3,8)**cycles
    return dict(m_cap=float(M),decays=n,cycles=cycles,resource_difference_upper=str(limit),
                normalized_release_upper=math.nextafter(float(2*limit),math.inf),
                inside_previous_resolution=bool(2*limit<parent.THRESHOLD))


def trials(pre,teacher,group,coeff,h):
    """Use the original update and causal order. Teacher events at t enter after release."""
    off=on=(0.,0.,0.,1.,0.)
    schedule=set(pre)
    us=set(teacher)
    base=[]
    induced=[]
    marks=[]
    for t in range(pre[-1]+1):
        p=int(t in schedule)
        y=int(t in us)
        off,r0=parent._step(off,t,p,y,False,group,coeff,h)
        on,r1=parent._step(on,t,p,y,True,group,coeff,h)
        if p:
            if off[2] or not 0<=r0<=1 or not 0<=r1<=1 or not math.isfinite(on[2]):
                raise ArithmeticError('local release')
            base.append(r0)
            induced.append(r1)
            marks.append(on[2])
    return np.asarray(base),np.asarray(induced),np.asarray(marks)


def compare(net):
    """Monotone interval only up to the first changed threshold decision."""
    result=[]
    for j,values in enumerate(net):
        v,g,ready=REST,0.,0
        times=[]
        trajectory=[]
        for t,inc in enumerate(values):
            gap=None
            if t>=ready:
                v=REST+A*(v-REST)+C*g
                gap=float(v-THRESHOLD)
                if v>THRESHOLD:
                    times.append(t)
                    v,g,ready=RESET,0.,t+REFRACTORY
                else:
                    g=B*g+inc
            trajectory.append((float(v),gap))
        result.append((times,trajectory))
    return result


def delta(x,y):
    different=sorted(set(x[0])^set(y[0]))
    return dict(first_changed_spike=different[0] if different else None,
                spike_slots_changed=len(different),
                max_voltage_change_mv=max(abs(a[0]-b[0]) for a,b in zip(x[1],y[1],strict=True)))


def expression(a,unit,y,roles,n,times,groups,coeff,h,monitor):
    """Rows are static, depletion-only, induction and two release envelopes."""
    net=np.zeros((7,n),np.float64)
    count=Counter()
    observed=defaultdict(list)
    first_change=None
    writers=set()
    peaks=dict(mark=0.,release=0.)
    for x,edge,m in a.inputs(y):
        ticks=[t for t in times[x] if t+DELAY<n]
        if not ticks:
            continue
        at=np.array(ticks,np.intp)+DELAY
        w=float(unit[a.lookup[x]])
        full=float(m*w)
        net[0,at]+=full
        if edge not in roles:
            net[1:,at]+=full
            continue
        pre,b,k,s=roles[edge]
        if pre!=x:
            raise ValueError('pair lookup')
        count['active_pairs']+=1
        count['selected_contact_emissions']+=len(ticks)*s
        count['signed_nonzero_pairs']+=int(w!=0)
        u,v,marks=trials(ticks,times[b],groups[k],coeff[k],h)
        count['pairs_with_mark_at_release']+=int(np.any(marks>0))
        changed=np.flatnonzero(u!=v)
        if len(changed):
            writers.add(x)
            count['changed_releases']+=len(changed)
            if w:
                t=int(at[changed[0]])
                if first_change is None or t<first_change:
                    first_change=t
        peaks['mark']=max(peaks['mark'],float(marks.max()))
        peaks['release']=max(peaks['release'],float(np.max(abs(u-v))))
        # Full contact weight is exact at unit normalized release.
        # Keep the nonselected residual. Every original edge contributes once.
        incoming=lambda r: full+(s*w)*(r-1.)
        net[1,at]+=incoming(u)
        net[2,at]+=incoming(v)
        # This bracket is around the represented, depletion-only release.
        # The absolute radius is the existing release resolution, not a
        # claim that exponentials across devices are correctly rounded.
        lo=np.maximum(0.,np.nextafter(u-float(parent.THRESHOLD),-np.inf))
        hi=np.minimum(1.,np.nextafter(u+float(parent.THRESHOLD),np.inf))
        net[3,at]+=incoming(lo if w>=0 else hi)
        net[4,at]+=incoming(hi if w>=0 else lo)
        net[5,at]+=incoming(0. if w>=0 else 1.)
        net[6,at]+=incoming(1. if w>=0 else 0.)
        observed[b].extend(ticks)
    static,off,on,lo,hi,zero,maximal=compare(net)
    if static[0]!=times[y]:
        raise ArithmeticError(('static row mismatched',y,static[0],times[y]))
    if monitor is not None and not np.array_equal(monitor,np.asarray(static[1],object)[:,0].astype(float)):
        raise ArithmeticError(('voltage mismatch',y))
    for k in ('active_pairs','selected_contact_emissions','changed_releases',
              'pairs_with_mark_at_release','signed_nonzero_pairs'):
        count[k]+=0
    def bracket(low,high):
        x=delta(low,high)
        exact=x['first_changed_spike'] is None
        if exact and low[0]!=off[0]:
            raise ArithmeticError('lost control outside envelope')
        if exact:
            x['smallest_threshold_margin_mv']=min(abs(p[1]) for route in (low,high)
                                      for p in route[1] if p[1] is not None)
        return dict(same_all_spikes=exact,**x)
    return dict(target=y,kind=a.kind[y],fast_output_unit=float(unit[a.lookup[y]]),
                selected_pairs=len(roles),contacts=sum(r[3] for r in roles.values()),
                teachers={b:dict(count=len(times[b]),first=min(times[b],default=None),
                     first_pre=min(observed[b],default=None)) for b in sorted({r[1] for r in roles.values()})},
                **count,peak=peaks,active_writers=len(writers),first_release_arrival=first_change,
                static_spikes=static[0],voltage_checked=monitor is not None,
                resource_only_spikes=off[0],induction_spikes=on[0],
                depletion_vs_static=delta(static,off),induction_vs_depletion=delta(off,on),
                at_previous_resolution=bracket(lo,hi),any_normalized_release=bracket(zero,maximal))


def run():
    with bindings_for(Path(parent.__file__).parent) as folder:
        h,groups,coeff=parent._load_inputs(folder)
    limits=[trace_bound(h,g) for g in groups]
    if not all(x['inside_previous_resolution'] for x in limits):
        raise ValueError('new resource bound needs a different envelope')
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,paths,_=published(root)
    roles=partition(a)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    report=dict(graph=GRAPH_ID,source=SUSTAINED,mask=PAIR_URL,mask_sha256=PAIRS_SHA,
                dt_ms=DT_MS,delay_ticks=DELAY,probe_delay_ns=DELAY_NS,groups=groups,
                normalized_radius=float(parent.THRESHOLD),common_pre_bound=limits,
                scope='fixed recorded inputs, artificial local rule, no biological inference',
                histories={})
    top=None
    for meta,data in histories():
        ids=list(map(int,data['receptor_ids']))
        if top is None:
            top=Topology(a,paths,vision,labels,on_path='relay',vertical='bilateral',
                         l2_return_to=ids)
            affected={a.lookup[y] for y in roles}
            if (any(affected.intersection(map(int,p)) for op in top.operators for p in op[:2])
                    or any(affected.intersection(map(int,p)) for p in top.l2_return[:2])
                    or set(roles).intersection(ids) or any(top.continuous[j] for j in affected)):
                raise ValueError('graded or external target requires separate replay')
        times=defaultdict(list)
        for t,b in data['events']:
            times[int(b)].append(int(t))
        n=meta['end_tick']
        if (meta['graded_pairs']!=top.owned or n!=len(data['volts']) or
                any(t!=sorted(set(t)) or t[0]<0 or t[-1]>=n for t in times.values())):
            raise ValueError('wrong context or unordered source')
        monitor={int(b):data['volts'][:,j] for j,b in enumerate(data['monitor'])}
        rows=[expression(a,unit,y,p,n,times,groups,coeff,h,monitor.get(y)) for y,p in sorted(roles.items())]
        entry=dict(ticks=n,targets=rows)
        report['histories'][meta['name']]=entry
        print('EXPRESSION',meta['name'],json.dumps(entry,allow_nan=False),flush=True)
    print('LOCAL_BOUND',json.dumps({k:v for k,v in report.items() if k!='histories'},allow_nan=False))
    Path('expression.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
