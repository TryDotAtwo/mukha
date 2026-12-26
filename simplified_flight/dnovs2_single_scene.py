"""Conditional DN replay using the recorded VS history from a single scene."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np

from .dnovs2_phase_replay import (BASELINE_PERIODS, DT_MS, REV, SHA, URL, VS,
                                   causal, simulate, stats)
from .premotor_phase_check import REST

SCENES = ('zero', 'positive', 'negative', 'zero_held', 'positive_held', 'negative_held')


def read(path):
    if path:
        blob = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as f:
            blob = f.read()
    if sha256(blob).hexdigest() != SHA:
        raise ValueError('wrong parent recording')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:') as archive:
        def read_part(name):
            with archive.extractfile('result/population/'+name) as f:
                return f.read()
        meta = json.loads(read_part('result.json'))
        with np.load(io.BytesIO(read_part('traces.npz')), allow_pickle=False) as traces:
            col = np.flatnonzero(traces['bodies'] == VS).item()
            def track(scene):
                if traces[scene+'_spikes'][:, col].any():
                    raise ValueError('source reset requires explicit spike handling')
                return traces[scene+'_point_voltage'][:, col].astype(float)
            prefix = track('common')
            recorded = {s:np.concatenate((prefix,track(s))) for s in SCENES}
    if (meta['induction'] is not False or meta['dt_ms'] != DT_MS
            or len(prefix) != meta['onset_tick']):
        raise ValueError('profile or clock mismatch')
    return len(prefix), recorded, meta['direction']['moving']['ticks_half_open']


def drive(v, stride):
    """One VS only. The fixed zero is the point model's rest value."""
    if not np.isfinite(v).all():
        raise ValueError('nonfinite source')
    return causal((v-REST)[None,:], stride)[0]


def distinguish(view):
    # Can an individual history be compatible with a different label
    # at ANY tested phase? Compare finite sets, without learning a decoder.
    def signature(train, kind):
        if kind == 'count':
            return int(train.sum())
        if kind == 'intervals':
            t = np.flatnonzero(train)
            return (len(t), np.diff(t).tobytes())
        return np.packbits(train).tobytes()

    result = {}
    for kind in ('count','intervals','train'):
        arms = [[signature(row,kind) for row in view[:,a]] for a in range(3)]
        library = [set(items) for items in arms]
        result[kind] = {
            'unique_to_own_scene': [
                sum(item not in library[(i+1)%3] and item not in library[(i+2)%3] for item in items)
                for i,items in enumerate(arms)],
            'ambiguous_with_opposite': [
                sum(item in library[3-i] for item in arms[i]) for i in (1,2)]}
    return result


def score(e, lo, hi):
    view = e[:,:,lo:hi]
    row = stats(e[:,[0,1,2,1,2]], lo, hi)
    return dict(n=len(view), both_signed=row['both_signed'],
                pos=row['pos_cut'], neg=row['neg_cut'],
                pair_equal=int((view[:,1]==view[:,2]).all(axis=1).sum()),
                phase_blind=distinguish(view))


def main(path):
    fork, records, (lo,hi) = read(path)
    stride = round(1/DT_MS)
    period = BASELINE_PERIODS[1]
    k = .5
    signals = np.stack([drive(records[s],stride) for s in SCENES])
    if lo!=fork or not np.all(signals[:,:fork]==signals[0,:fork]):
        raise ValueError('inconsistent prefix or motion window')
    # The disconnected tonic arm is supplied to the existing checked
    # integrator as a parallel control, never to any other arm.
    events,_,tone = simulate(np.vstack([np.zeros(signals.shape[1]),signals]),period,k)
    if (not np.all(events[:,1:,:fork]==events[:,1:2,:fork])
            or not np.any(signals[1]!=signals[2])):
        raise ValueError('inconsistent event prefix or blank contrast')
    report = dict(parent=REV,vs=VS,reset_mv=REST,period=period,k=k,
                  sample_stride_ticks=stride,tonic_mv=tone,onset=fork,end=signals.shape[1],
                  arms=['disconnected',*SCENES],
                  vs_relative_rest_mv=[float(signals.min()),float(signals.max())],
                  prefix_events_changed_vs_disconnected=int(
                      (events[:,0,:fork]!=events[:,1,:fork]).any(1).sum()))
    print('ONLINE_META',json.dumps(report),flush=True)
    for name,index in (('live',1),('held',4)):
        group = events[:,index:index+3]
        row = {window:score(group,lo,stop)
               for window,stop in [('moving',hi),('all',signals.shape[1])]}
        report[name] = row
        print('ONLINE',name,json.dumps(row),flush=True)
    out = Path('one-stream')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'events.npz',
                        coordinates=np.column_stack(np.nonzero(events)).astype(np.int32))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path)
    main(cli.parse_args().source)
