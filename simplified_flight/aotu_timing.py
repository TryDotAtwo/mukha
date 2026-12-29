"""Recover singleton detections at acquisition resolution, conditional on the causal kernel."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from scipy.signal import lfilter
from .aotu_electrical import animals,columns,PERIOD,ARCHIVES
from .aotu_rate import ACQUISITION_HZ,STRIDE,HEIGHT,SHAPE,SUPPORT,FALL,TAU,recover


def times(rate):
    counts,record = recover(rate)
    if counts is None or record['max_count']>1:
        raise ValueError('non-singleton bins need a different inversion')
    # The expired interval covers at most two coarse bins, each with
    # at most one event. The uncertainty is smaller than the minimum
    # separation between adjacent possible ages in the new bin.
    tail = 2*np.exp(-(SUPPORT+1)/TAU)
    err = record['allowance']
    shape = SHAPE[:STRIDE]
    if tail+2*err>=np.min(-np.diff(shape)):
        raise ValueError('age weights not separated')
    raw = np.asarray(rate,dtype=np.float64)
    bins = np.flatnonzero(counts)
    delta = (raw-np.r_[0.,raw[:-1]]*FALL)/HEIGHT
    hit = (delta[bins,None]>=shape-tail-err)&(delta[bins,None]<=shape+err)
    if not np.all(hit.sum(axis=1)==1):
        raise ArithmeticError('sample age not uniquely identified')
    age = hit.argmax(axis=1)
    ticks = bins*STRIDE-age
    if np.any(ticks<0) or np.any(np.diff(ticks)<=0):
        raise ArithmeticError('invalid order')
    # Independent forward convolution at stored samples. Each event
    # starts at its observed age, contributes through SUPPORT inclusive
    # and is subtracted on the very next stored sample after expiry.
    off = (ticks+SUPPORT)//STRIDE+1
    inject = np.zeros(len(raw))
    inject[bins] = shape[age]
    take = off<len(raw)
    np.add.at(inject,off[take],-np.exp(-(off[take]*STRIDE-ticks[take])/TAU))
    local_error = float(np.max(np.abs(inject-delta)))
    prediction = lfilter([HEIGHT],[1.,-FALL],inject)
    max_error = float(np.max(np.abs(raw-prediction)))
    if local_error>err or max_error>HEIGHT*err/(1-FALL):
        raise ArithmeticError(('forward disagreement',local_error,max_error))
    return ticks,max_error,local_error


def evaluate(root,folder,kind):
    source = json.loads((folder/(kind+'_electrical.json')).read_text())
    if source['md5']!=ARCHIVES[kind] or source['type']!=kind:
        raise ValueError('unmatched archive')
    result = dict(source=source['source'],kind=kind,acquisition_hz=ACQUISITION_HZ,
                  period=PERIOD,subjects={})
    pooled = Counter()
    short = []
    least = None
    forward = 0.
    local = 0.
    for name,data in animals(root,kind):
        prior = source['animals'][name]
        known = {(r['condition'],r['trial']):r for r in prior['detector']}
        rows = []
        for condition,trial,x in columns(data):
            if (condition,trial) not in known:
                continue
            ticks,e,u = times(x['spikert'])
            if known[condition,trial]['detections']!=len(ticks):
                raise ArithmeticError('detection total')
            forward = max(e,forward)
            local = max(u,local)
            dt = np.diff(ticks)
            gap = int(dt.min()) if len(dt) else None
            if gap is not None:
                least = gap if least is None else min(gap,least)
            n = int((dt<PERIOD).sum())
            if n:
                j = int(dt.argmin())
                short.append(dict(subject=name,condition=condition,trial=trial,
                                  raw_pair=ticks[j:j+2].tolist()))
            rows.append(dict(condition=condition,trial=trial,n=len(ticks),minimum_raw=gap,
                              too_close=n,max_error_hz=e,max_error_innovation=u))
            pooled.update(sweeps=1,events=len(ticks),short_intervals=n,
                          short_sweeps=int(n>0),bins=len(x['spikert']))
        if len(rows)!=len(known):
            raise ArithmeticError('missing sweep')
        result['subjects'][name] = rows
    result.update(totals=pooled,minimum=least,max_error_hz=forward,max_error_innovation=local,
                  shortest_in_each_failing_sweep=short)
    print(kind,dict(pooled),least,forward,local,short[:1])
    (folder/(kind+'_timing.json')).write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
