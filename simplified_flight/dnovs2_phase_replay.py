"""Causal replay of graded VS contrasts into an isolated conditional DNOVS2.

This is a sensitivity experiment. The recorded full-graph trajectories never
receive the hypothetical output. No feedback, learning or muscle drive is used.
"""
import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np

from .dnovs2_working_point import (BASELINE_PERIODS, DT_MS, REFRACTORY_TICKS,
    TAU_MS, THRESHOLD_FROM_RESET_MV as GAP, TRANSFER_FRACTIONS, PROBE_TICKS, spike_probe)



REV = '2f75000bb2293d3896626f5918affa4c0583d50d'
URL = ('https://huggingface.co/datasets/TryDotAtwo/mukha-flight-dual-20261226/'
       f'resolve/{REV}/MaleCNS-generated-results.tar')
SHA = 'd014a1d56b7c210babad797a8bcf81a3b0d37b2ffc5e077ab9bb81c55f69194f'
VS = 10112
ARMS = ('cut', 'positive', 'negative', 'positive_held', 'negative_held')


def read_data(path):
    if path is None:
        with urlopen(URL, timeout=90) as response:
            blob = response.read()
    else:
        blob = path.read_bytes()
    if sha256(blob).hexdigest() != SHA:
        raise ValueError('unexpected data revision')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:') as tar:
        def get(name):
            with tar.extractfile('result/population/'+name) as stream:
                return stream.read()
        meta = json.loads(get('result.json'))
        if meta['induction'] is not False or meta['dt_ms'] != DT_MS:
            raise ValueError('unexpected profile')
        with np.load(io.BytesIO(get('traces.npz')), allow_pickle=False) as traces:
            i = np.flatnonzero(traces['bodies'] == VS).item()
            def v(arm):
                if traces[arm+'_spikes'][:, i].any():
                    raise ValueError('VS spike makes reset voltage ambiguous')
                return traces[arm+'_point_voltage'][:, i]
            origin = meta['onset_tick']
            if len(v('common')) != origin:
                raise ValueError('inconsistent common prefix')
            dvs = np.stack([np.zeros_like(v('zero'))] + [
                v(name) - v('zero_held' if name.endswith('_held') else 'zero')
                for name in ARMS[1:]])
    if not np.isfinite(dvs).all() or not dvs[1:3].any():
        raise ValueError('invalid or blank VS contrast')
    return origin, dvs, {k:v['ticks_half_open'] for k,v in meta['direction'].items()}


def causal(dvs, stride):
    """Use the latest completed sample, from before the current interval."""
    index = np.arange(dvs.shape[1]) // stride * stride - 1
    return np.where(index >= 0, dvs[:, index], 0.)


def simulate(src, period, k):
    """All phases share the same unperturbed schedule across all arms."""
    q = math.exp(-DT_MS / (TAU_MS * (1-k)))
    r = REFRACTORY_TICKS
    phase = np.arange(1,period+1)
    tone = GAP / -math.expm1(math.log(q)*(period-r-.5))
    v = np.broadcast_to((tone*(1-q**np.maximum(phase-r,0)))[:,None],
                        (period,len(src))).copy()
    ready = np.broadcast_to((r-phase)[:,None],v.shape).copy()
    events = np.empty((*v.shape,src.shape[1]),dtype=bool)
    drive = (1-q)*(tone+k*src)
    for t, u in enumerate(drive.T):
        ok = t >= ready
        emit = ok & (v > GAP)
        events[:,:,t] = emit
        ready[emit] = t+r
        v = np.where(ok & ~emit,q*v + u,0.)
    # The established scalar implementation supplies one complete phase
    # and an independent count check on its original integration interval.
    counts, sample, _, which = spike_probe(src,k,period)
    if (not np.array_equal(events[which-1],sample) or
            not np.array_equal(events[:,:,1000:3000].sum(2),counts)):
        raise ArithmeticError('disagreement with the existing phase model')
    if (not np.array_equal(events[:,0], (phase[:,None]+np.arange(src.shape[1]))%period==0)
            or (k==0 and np.any(events!=events[:,:1]))):
        raise ArithmeticError('cut or zero transmission changed phase')
    return events, q, tone


def unchanged_intervals(src, period, k, q, ticks, stops):
    """Exact no-divergence intervals in the real-valued recurrence.

    Conditional on the cut event history through t-1, the prepared voltage at
    t is A(age)*E + d(t). E is tonic equilibrium above reset. The cut spikes
    iff age == period. At other ages it must stay at or below threshold.
    Intersect those conditions up to each horizon. No unobserved continuation
    after a mismatch is needed to decide the first divergence.
    """
    r = REFRACTORY_TICKS
    a = -np.expm1(math.log(q)*np.maximum(0,np.arange(period+1)-r))
    low, high = GAP/a[period], GAP/a[period-1]
    # For an ordinal age the visual perturbation since the last reset is
    # the same truncated exponential filter for every phase. A zero prefix
    # before the fork also handles the first, incomplete period.
    acc = np.zeros((len(src),ticks+1))
    for t in range(ticks):
        acc[:,t+1] = q*acc[:,t]+((1-q)*k)*src[:,t]
    results = {}
    for stop in stops:
        bounds = np.empty((period,len(src),2))
        bounds[:,:,0] = low
        bounds[:,:,1] = high
        results[stop] = bounds
    for age in range(r+1,period+1):
        steps = age-r
        delta = acc[:,:ticks].copy()
        delta[:,steps:] -= q**steps*acc[:,:ticks-steps]
        threshold = (GAP-delta)/a[age]
        # Column j represents time j mod period, hence phase age-j mod period.
        rows = (age-1-np.arange(period))%period
        for stop,b in results.items():
            n = (stop+period-1)//period
            x = np.full((len(src),n*period), -np.inf if age==period else np.inf)
            x[:,:stop] = threshold[:,:stop]
            cut = x.reshape(len(src),n,period)
            if age==period:
                b[rows,:,0] = np.maximum(low,cut.max(axis=1).T)
            else:
                b[rows,:,1] = np.minimum(b[rows,:,1],cut.min(axis=1).T)
    return low,high,results


def stats(e, start, stop):
    view = e[:,:,start:stop]
    n = view.sum(axis=2)
    # Label a direction by the first unequal tick, not by a later offset
    # or by a spike matched across a window boundary.
    def pair(i,j):
        a,b = view[:,i],view[:,j]
        different = a!=b
        any_diff = different.any(1)
        t = different.argmax(1)
        winner = np.where(any_diff,np.where(a[np.arange(len(t)),t],1,-1),0)
        first = t[any_diff]
        diff = n[:,i]-n[:,j]
        return dict(earlier=int((winner>0).sum()), later=int((winner<0).sum()),
                    identical=int((winner==0).sum()),
                    changed_with_equal_count=int((any_diff & (diff==0)).sum()),
                    counts_higher_equal_lower=[int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())],
                    mean_count_delta=float(diff.mean()),
                    first_changed_offset=None if not len(first) else int(first.min())), winner
    plus,p = pair(1,0)
    minus,m = pair(2,0)
    between,_ = pair(1,2)
    held,_ = pair(3,4)
    return dict(pos_cut=plus,neg_cut=minus,pos_neg=between,held_pos_neg=held,
                both_signed=int(((p>0)&(m<0)).sum()),
                held_both_signed=int(((pair(3,0)[1]>0)&(pair(4,0)[1]<0)).sum()))


def run(path, output):
    origin,raw,windows_absolute = read_data(path)
    windows = {name:(lo-origin,hi-origin) for name,(lo,hi) in windows_absolute.items()}
    windows['all'] = (0,raw.shape[1])
    if any(not 0<=a<b<=raw.shape[1] for a,b in windows.values()):
        raise ValueError('invalid analysis window')
    stride = round(1./DT_MS)
    if origin%stride:
        raise ValueError('misaligned recording start')
    primary = (BASELINE_PERIODS[1],.5,stride)
    cases = {}
    arrays = {}
    report = dict(source_revision=REV,vs_body=VS,dt_ms=DT_MS,fork=origin,
        windows_relative=windows,arm_order=ARMS,interval_convention='(lower, upper]',
        scope='Conditional one-cell replay of voltage contrasts. No feedback or induction.',
        peak_abs_input_mv=np.max(np.abs(raw),axis=1).tolist(),cases=cases)
    for step in (stride,1):
        src = causal(raw,step)
        for period in BASELINE_PERIODS:
            for k in TRANSFER_FRACTIONS:
                if step!=stride and (period,k)!=primary[:2]:
                    continue
                key = f'p{period}_k{k:g}_s{step}'
                e,q,tone = simulate(src,period,k)
                rows = {name:stats(e,a,b) for name,(a,b) in windows.items()}
                item = dict(period=period,k=k,stride=step,tonic_mv=tone,windows=rows)
                cases[key] = item
                arrays[key+'_events'] = np.column_stack(np.nonzero(e)).astype(np.int32)
                if (period,k)==primary[:2]:
                    stops = sorted({end for _,end in windows.values()})
                    lo,hi,bounds = unchanged_intervals(src,period,k,q,src.shape[1],stops)
                    item['period_tonic_interval_mv'] = [lo,hi]
                    item['sensitivity'] = {}
                    for stop,values in bounds.items():
                        prediction = (tone>values[:,:,0]) & (tone<=values[:,:,1])
                        unchanged = (e[:,:,:stop]==e[:,:1,:stop]).all(2)
                        if not np.array_equal(prediction,unchanged):
                            raise ArithmeticError(f'interval/trace mismatch at {stop}')
                        arrays[f'{key}_silent_intervals_{stop}'] = values
                        width = np.maximum(0,values[:,:,1]-values[:,:,0])/(hi-lo)
                        item['sensitivity'][stop] = dict(
                            phases_always_changed=(width==0).sum(0).tolist(),
                            mean_unchanged_width_fraction=width.mean(0).tolist(),
                            min_unchanged_width_fraction=width.min(0).tolist(),
                            max_unchanged_width_fraction=width.max(0).tolist())
                    print('PRIMARY',key,json.dumps({a:rows[a] for a in ('moving','all')}),flush=True)
                    print('WIDTH',key,json.dumps(item['sensitivity']),flush=True)
                print('SUMMARY',key,*(str((name,z['both_signed'],z['pos_neg']['identical'],
                    z['pos_neg']['changed_with_equal_count'])) for name,z in rows.items()),flush=True)
    if raw.max()>=GAP:
        raise ValueError('passive quiet upper bound requires explicit replay')
    report['quiet_no_spike_bound_mv'] = max(TRANSFER_FRACTIONS)*float(np.max(raw))
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output/'phases.npz',**arrays)
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('dn-phase'))
    options=parser.parse_args()
    run(options.source,options.output)
