"""Follow continuous-time DN events to a passive, refractory point relay.

The archived result is read on a remote worker. These conditional currents
do not control the simulated flight. Time is in native tick units.
"""
from pathlib import Path
import argparse
import json
import math

from numba import njit
import numpy as np

from . import premotor_phase_check as cell
from .dnovs2_phase_replay import REV, DT_MS, TAU_MS, BASELINE_PERIODS

GAP = cell.THRESHOLD-cell.REST
TM, TS = -1./math.log(cell.A), -1./math.log(cell.B)


@njit
def voltage(v,g,elapsed):
    slow = math.exp(-elapsed/TM)
    fast = math.exp(-elapsed/TS)
    return v*slow + g*TS/(TM-TS)*(slow-fast)


@njit
def rising_hit(v,g,dt):
    # On a constant-input-free segment the derivative changes sign at
    # most once. Never let the descending branch hide an earlier crossing.
    if g<=v or dt<=0.:
        return -1.
    k = TS/(TM-TS)
    hi = min(dt, math.log((TM/TS)*k*g/(v+k*g))/(1./TS-1./TM))
    if voltage(v,g,hi)<=GAP:
        return -1.
    lo = 0.
    while True:
        mid = (lo+hi)/2
        if mid==lo or mid==hi:
            return hi
        if voltage(v,g,mid)>GAP:
            hi = mid
        else:
            lo = mid


@njit
def follow(dn, bg, amps, weight, begin, end, refractory, events):
    t = float(begin)
    v = g = 0.
    ready = t
    n = i = j = 0
    while t<end:
        td = dn[i] if i<len(dn) and np.isfinite(dn[i]) else math.inf
        tb = bg[j] if j<len(bg) else math.inf
        at = min(td,tb,float(end))
        dt = at-t
        hit = rising_hit(v,g,dt)
        if hit>=0.:
            firing = t+hit
            if 0<=firing<end:
                events[n] = firing
                n+=1
            ready = firing+refractory
            v = g = 0.
        else:
            v = voltage(v,g,dt)
            g *= math.exp(-dt/TS)
        t = at
        # The reset drops arrivals during the refractory interval.
        if t==td:
            if t>=ready:
                g+=weight
            i+=1
        if t==tb:
            if t>=ready:
                g+=amps[j]
            j+=1
    return n


@njit
def compare(stims, bg_times, bg_amplitudes, w, burn, end, split, refractory):
    n,m = len(stims),len(bg_times)
    out=np.full((n,m,2,5),np.nan)
    # Including one event at the left endpoint, no interval shorter
    # than the refractory time is possible.
    events=np.empty((3,1+end//refractory))
    lengths=np.empty(3,dtype=np.int64)
    for j in range(m):
        for i in range(n):
            for arm in range(3):
                lengths[arm] = follow(stims[i,arm],bg_times[j],bg_amplitudes[j],
                                        w,-burn,end,refractory,events[arm])
            for h in range(2):
                upto=split if h==0 else end
                common=lengths.min()
                for arm in range(3):
                    k=np.searchsorted(events[arm,:lengths[arm]],float(upto))
                    out[i,j,h,arm]=k
                    common=min(common,k)
                if common>0:
                    for arm in range(1,3):
                        out[i,j,h,arm+2]=events[arm,common-1]-events[0,common-1]
    return out


def timed_input(times,period,burn,end):
    if period!=times.shape[0]:
        raise ValueError('expected one initial age per native step of the cycle')
    past=np.arange(-burn-cell.DELAY,0)
    rows=[]
    for i in range(period):
        emitted=past[(past+i+1)%period==0]
        rows.append(np.column_stack([emitted+cell.DELAY]*3).T)
    n=max(r.shape[1] for r in rows)
    stimuli=np.full((period,3,n+times.shape[2]),np.nan)
    for i,arr in enumerate(rows):
        length=arr.shape[1]
        stimuli[i,:,:length]=arr
        stimuli[i,:,length:length+times.shape[2]]=times[i,:3]+cell.DELAY
    return stimuli


def make_background(contacts,period,staggered,burn,end):
    if not contacts:
        return np.empty((1,0)),np.empty((1,0))
    offsets=period*np.arange(len(contacts))//len(contacts) if staggered else np.zeros(len(contacts),int)
    pulse=np.zeros(period)
    np.add.at(pulse,offsets,np.asarray(contacts)*cell.CONTACT_WEIGHT)
    t=np.arange(-burn,end)
    arrivals=[]
    for phase in range(period):
        a=pulse[(t-cell.DELAY-phase)%period]
        rows=a>0
        arrivals.append((t[rows],a[rows]))
    n=max(len(x) for x,y in arrivals)
    times=np.full((period,n),np.inf)
    amps=np.zeros_like(times)
    for i,(x,y) in enumerate(arrivals):
        times[i,:len(x)]=x
        amps[i,:len(x)]=y
    return times,amps


def summarize(values):
    valid=np.isfinite(values[:,:,3])
    p,m=values[:,:,3],values[:,:,4]
    joint=valid & (p<0)&(m>0)
    both=valid & (p<=-1)&(m>=1)
    return dict(n=valid.size,common_event=int(valid.sum()),
                any_count_difference=int(np.any(values[:,:,1:3]!=values[:,:,:1],axis=2).sum()),
                signed=int(joint.sum()), signed_one_tick=int(both.sum()),
                negative_at_least_tick=int((valid & (abs(m)>=1)).sum()),
                negative_later_by_tick=int((valid & (m>=1)).sum()),
                positive_at_least_tick=int((valid & (abs(p)>=1)).sum()),
                phases_signed_all_backgrounds=int(both.all(axis=1).sum()),
                median_shift_us=(np.median(values[:,:,3:][valid],axis=0)*DT_MS*1000).tolist()
                                 if valid.any() else None)


def source(archived):
    if archived and (archived/'relay.npz').is_file():
        info=json.loads((archived/'result.json').read_bytes())
        with np.load(archived/'relay.npz',allow_pickle=False) as r:
            times=r['fixed_rate_times_ticks']
        if (tuple(info['edge'])!=cell.VISUAL or info['phase_key']!='p333_k0.5_s10'
            or info['exact']['fixed_rate']['period_ticks']!=len(times)):
            raise ValueError('different source condition')
        # The recorded clock and comparison horizons are defined in the
        # annotated exposure metadata for the published stimulus.
        from .dnovs2_phase_replay import read_data
        origin,raw,windows=read_data(None)
        if origin!=info['origin']:
            raise ValueError('different fork')
    else:
        from .dnovs2_phase_replay import read_data
        from .dnovs2_relay_time import continuous
        origin,raw,windows=read_data(None)
        fields={}
        period=BASELINE_PERIODS[1]
        k=.5
        loaded=TAU_MS*(1-k)/DT_MS
        tone=GAP/(-math.expm1(-(period-cell.REFRACTORY-.5)/loaded))
        continuous(raw,dict(period=period,k=k,stride=round(1/DT_MS),tonic_mv=tone),
                   {'moving':windows['moving'][1]-origin,'all':raw.shape[1]},fields)
        times=fields['fixed_rate_times_ticks']
    return origin,times,raw.shape[1],windows['moving'][1]-origin


def run(folder):
    origin,times,end,split=source(folder)
    period=len(times)
    burn=cell.BURN_IN
    inputs=timed_input(times,period,burn,end)
    # One isolated impulse at threshold can rise and fall between
    # events. The next event alone must not decide whether that happened.
    peak_time=math.log(TM/TS)/(1/TS-1/TM)
    w=2*GAP/voltage(0.,1.,peak_time)
    storage=np.empty(1)
    n=follow(np.array([0.]),np.empty(0),np.empty(0),w,0.,float(end),cell.REFRACTORY,storage)
    if n!=1 or not (0<storage[0]<peak_time) or not math.isclose(voltage(0.,w,storage[0]),GAP,rel_tol=1e-12):
        raise ArithmeticError('hidden peak')
    cases=[('rest',(),1,False)]
    for size in (1,len(cell.BACKGROUND)):
        counts=tuple(row[2] for row in cell.BACKGROUND[:size])
        for p in cell.PERIODS:
            for stagger in ((False,True) if size>1 else (False,)):
                cases.append((f'n{size}_p{p}_'+('staggered' if stagger else 'aligned'),counts,p,stagger))
    results = dict(origin=origin,source_revision=REV,edge=cell.VISUAL,
                   tick_ms=DT_MS,period=period,split=split,end=end,cases={})
    arrays={}
    for name,counts,p,stagger in cases:
        bt,ba=make_background(counts,p,stagger,burn,end)
        data=compare(inputs,bt,ba,cell.VISUAL[2]*cell.CONTACT_WEIGHT,burn,end,split,cell.REFRACTORY)
        arrays[name]=data
        summary={key:summarize(data[:,:,i]) for i,key in enumerate(('moving','all'))}
        results['cases'][name]=summary
        print('CASCADE',name,json.dumps(summary),flush=True)
    out=Path('cascade')
    out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'cascade.npz',**arrays)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--archived',type=Path)
    run(cli.parse_args().archived)
