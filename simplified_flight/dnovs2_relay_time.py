"""Distinguish DN spike-time discretization from loss at the next point relay.

Replay only. No graph edges are added to the embodied runtime.
"""
import argparse
import json
import math
from pathlib import Path

from numba import njit
import numpy as np

from . import premotor_phase_check as relay
from .dnovs2_phase_replay import ARMS, GAP, DT_MS, REFRACTORY_TICKS, REV, TAU_MS, causal, read_data


@njit
def crossings(drive, hold, duration, gap, tau, refractory, tonic, period, phases):
    """Time is measured in model ticks. Propagate exactly between input changes."""
    # With no drive in the common prefix, use the same fraction of a period
    # until the next cut spike for every stimulus and its control.
    result = np.full((phases, len(drive), 1+duration//refractory), np.nan)
    for phase in range(phases):
        age = (phase+1)*period/phases
        for arm in range(len(drive)):
            t = max(0., refractory-age)
            v = -tonic*math.expm1(-max(0., age-refractory)/tau)
            j = 0
            while t < duration:
                i = int(t)//hold
                end = min((i+1)*hold, duration)
                target = tonic+drive[arm,i]
                dt = end-t
                hit = math.inf
                if v>=gap:
                    hit = 0.
                elif target>gap:
                    hit = tau*math.log1p((gap-v)/(target-gap))
                if hit<=dt:
                    t += hit
                    if t >= duration:
                        break
                    result[phase,arm,j] = t
                    j += 1
                    v = 0.
                    t += refractory
                else:
                    v += (target-v)*(-math.expm1(-dt/tau))
                    t = end
    return result


def continuous(raw, item, horizons, arrays):
    period, k, stride = item['period'],item['k'],item['stride']
    tau = TAU_MS*(1-k)/DT_MS
    drive = np.ascontiguousarray(k*causal(raw,stride)[:,::stride])
    out = {}
    for condition, tone in (
            ('fixed_equilibrium',item['tonic_mv']),
            ('fixed_rate',GAP / -math.expm1(-(period-REFRACTORY_TICKS)/tau))):
        effective = REFRACTORY_TICKS - tau*math.log1p(-GAP/tone)
        x = crossings(drive,stride,raw.shape[1],GAP,tau,REFRACTORY_TICKS,tone,effective,period)
        # Compare the analytic period against the entire unforced branch.
        expected = effective*(np.arange(x.shape[2])[None,:]
                              + np.arange(period-1,-1,-1)[:,None]/period)
        valid = np.isfinite(x[:,0])
        err = float(np.max(abs(expected[valid]-x[:,0][valid])))
        # An exact spike at the open endpoint may round to the preceding
        # floating point value. Exclude boundary-ambiguous ordinals.
        if np.any((expected<raw.shape[1]-err)&~valid):
            raise RuntimeError('missing interior cut event')
        arrays[condition+'_times_ticks'] = x
        row = out[condition] = dict(tonic_mv=tone,period_ticks=effective,cut_max_error_ticks=err)
        for key,end in horizons.items():
            # The last spike ordinal completed in all three histories before
            # the horizon, counting from the common fork. No window rematching.
            n = np.min((x[:,:3] < end-err).sum(2),axis=1)
            if np.any(n==0):
                raise ValueError('no shared ordinal before the requested horizon')
            t = x[np.arange(period),:3,n-1]
            shifts = t[:,1:]-t[:,:1]
            arrays[condition+'_'+key+'_shifts_ticks'] = shifts
            row[key] = dict(
                signed_phases=int(((shifts[:,0]<-err)&(shifts[:,1]>err)).sum()),
                pos_us=(np.quantile(shifts[:,0], [0,.5,1])*DT_MS*1000).tolist(),
                neg_us=(np.quantile(shifts[:,1], [0,.5,1])*DT_MS*1000).tolist(),
                smaller_than_one_tick=(abs(shifts)<1).sum(0).tolist())
        print('EXACT',condition,json.dumps(row),flush=True)
    return out


@njit
def pair_replay(visual, background, duration, burn, delay, rest, threshold, refractory, a, b, c):
    """Compare paired drives, including shared negative-time history already in visual."""
    n, _, _ = visual.shape
    m = len(background)
    # First mismatched tick, paired counts, peak prepared excursion above
    # rest and largest absolute change through the first diverging threshold.
    result = np.empty((n,m,5))
    for i in range(n):
        for j in range(m):
            va = vb = rest
            ga = gb = 0.
            ra = rb = -burn
            ca = cb = 0
            high = rest
            first = -1
            peak = 0.
            p = (-burn-delay-j)%m
            for t in range(-burn,duration):
                stim = background[p]
                p += 1
                if p==m:
                    p=0
                ea = eb = False
                if t>=ra:
                    va = rest+a*(va-rest)+c*ga
                    ea = va>threshold
                    ga = b*ga+visual[i,0,t+burn]+stim
                if t>=rb:
                    vb = rest+a*(vb-rest)+c*gb
                    eb = vb>threshold
                    gb = b*gb+visual[i,1,t+burn]+stim
                if t>=0:
                    high = max(high,va,vb)
                    if first<0:
                        peak=max(peak,abs(va-vb))
                        if ea!=eb:
                            first=t
                    ca+=int(ea)
                    cb+=int(eb)
                if ea:
                    va=rest
                    ga=0.
                    ra=t+refractory
                if eb:
                    vb=rest
                    gb=0.
                    rb=t+refractory
            result[i,j,0]=first
            result[i,j,1]=ca
            result[i,j,2]=cb
            result[i,j,3]=high-rest
            result[i,j,4]=peak
    return result


def conduct(events,period,live,cut,burn):
    # At t=-burn the relay is at rest. Include the tonic history and
    # all in-flight events, including negative emission times reaching t>=0.
    ticks=events.shape[2]
    emit=np.arange(-burn-relay.DELAY,ticks-relay.DELAY)
    past=emit<0
    drives=np.empty((period,2,len(emit)))
    for j,arm in enumerate((live,cut)):
        drives[:,j,:][:,past]=(np.arange(1,period+1)[:,None]+emit[None,past])%period==0
        drives[:,j,:][:,~past]=events[:,arm,:ticks-relay.DELAY]
    drives*=relay.VISUAL[2]*relay.CONTACT_WEIGHT
    return drives


def relay_test(events, moving, arrays):
    period,_,duration=events.shape
    groups = [('rest',(),1,False)]
    for n in (1,len(relay.BACKGROUND)):
        contacts=tuple(row[2] for row in relay.BACKGROUND[:n])
        for p in relay.PERIODS:
            for shifted in ([False,True] if n>1 else [False]):
                groups.append((f'n{n}_p{p}_'+('staggered' if shifted else 'aligned'),contacts,p,shifted))
    settings=(relay.DELAY,relay.REST,relay.THRESHOLD,relay.REFRACTORY,relay.A,relay.B,relay.C)
    checked = False
    out={}
    for arm in (1,2):
        label=ARMS[arm]
        if np.array_equal(events[:,arm],events[:,0]):
            out[label]={'identical_input_all_phases':True}
            print('RELAY',label,'identical input in every phase',flush=True)
            continue
        drives=conduct(events,period,arm,0,relay.BURN_IN)
        cases=out[label]={}
        for name,contacts,m,shifted in groups:
            background=np.zeros(m)
            if contacts:
                offsets=m*np.arange(len(contacts))//len(contacts) if shifted else np.zeros(len(contacts),dtype=int)
                np.add.at(background,offsets,relay.CONTACT_WEIGHT*np.asarray(contacts))
            y=pair_replay(drives,background,duration,relay.BURN_IN,*settings)
            arrays[label+'_'+name]=y
            first,ca,cb,high,peak=y.transpose(2,0,1)
            changed=first>=0
            if changed.any() and first[changed].min()<np.flatnonzero(
                    (events[:,arm]!=events[:,0]).any(axis=0))[0]+relay.DELAY+1:
                raise RuntimeError('relay response precedes transmission')
            if not checked and changed.any():
                # The original replay indexes the input from zero. Rotate its
                # periodic offsets to cover this test's negative-time prefix.
                i,j=np.argwhere(changed)[0]
                z,_,_=relay.replay(drives[i].T,contacts,m,shifted,burn=0)
                train=z[relay.BURN_IN:,:,(j+relay.BURN_IN)%m]
                times=np.flatnonzero(train[:,0]!=train[:,1])
                if not len(times) or times[0]!=first[i,j] or not np.array_equal(train.sum(0),y[i,j,1:3]):
                    raise ArithmeticError('optimized relay disagrees with original point replay')
                checked = True
                print('REFERENCE',name,int(i),int(j),flush=True)
            row = dict(n=changed.size,spiking_cut=int((cb>0).sum()),any_change=int(changed.sum()),
                changed_in_motion=int((changed&(first<moving)).sum()),
                count_more=int((ca>cb).sum()), count_less=int((ca<cb).sum()),
                timing_only=int((changed&(ca==cb)).sum()),
                phases_any_background=int(changed.any(axis=1).sum()),
                phases_all_backgrounds=int(changed.all(axis=1).sum()),
                peak_before_divergence_mv=float(peak.max()),peak_above_rest_mv=float(high.max()),
                first_relative_tick=int(first[changed].min()) if changed.any() else None)
            cases[name]=row
            print('RELAY',label,name,json.dumps(row),flush=True)
    return out


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--phases',type=Path,default=Path('dn-phase'))
    cli.add_argument('--source',type=Path)
    cli.add_argument('--output',type=Path,default=Path('relay-results'))
    opt=cli.parse_args()
    parent=json.loads((opt.phases/'summary.json').read_bytes())
    if parent['source_revision']!=REV or parent['arm_order']!=list(ARMS):
        raise ValueError('incompatible phase artifact')
    key='p333_k0.5_s10'
    item=parent['cases'][key]
    origin,raw,windows=read_data(opt.source)
    if origin!=parent['fork'] or len(raw[0])!=parent['windows_relative']['all'][1]:
        raise ValueError('stimulus and event clocks differ')
    events=np.zeros((item['period'],len(ARMS),raw.shape[1]),dtype=bool)
    with np.load(opt.phases/'phases.npz',allow_pickle=False) as data:
        events[tuple(data[key+'_events'].T)] = True
    horizons=dict(moving=windows['moving'][1]-origin,all=raw.shape[1])
    arrays={}
    out=dict(phase_key=key,origin=origin,edge=relay.VISUAL,background=relay.BACKGROUND,
             exact=continuous(raw,item,horizons,arrays),
             receiver=relay_test(events,horizons['moving'],arrays))
    opt.output.mkdir(exist_ok=True)
    (opt.output/'result.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(opt.output/'relay.npz',**arrays)


if __name__=='__main__':
    main()
