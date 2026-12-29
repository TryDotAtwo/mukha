"""Retrospective decomposition of optical transfer loss. No new neural run."""
import json
from pathlib import Path
from sys import argv

import numpy as np

from .claw_swing_predict import DATA, RAMPS, SWING, data, records

NREF = 10  # Mamiya et al., Methods, Image processing and cluster analysis


def low(trace):
    return np.array([np.min(np.convolve(v, np.ones(NREF)/NREF, mode='valid'))
                     for v in trace.T])


def mse(x):
    return float(np.mean(x*x))


def assess(y, p):
    # A common multiplier per whole trace, never adjusted frame by frame.
    v = 1+p
    if not np.all(v>0) or not np.all(y>-1):
        raise ValueError('nonpositive intensity')
    base = low(v)
    q = v/base-1
    def metric(pred):
        return dict(mean=mse(pred.mean(axis=1)-y.mean(axis=1)),
                    temporal_dc=mse(np.mean(pred-y)),
                    fixed=mse(pred-y), reversed=mse(pred[:,::-1]-y))
    candidates = []
    for shift in (False, True):
        f = v[:,::-1] if shift else v
        alpha = ((1+y)*f).sum(axis=0)/(f*f).sum(axis=0)
        candidates.append(dict(swapped=shift, oracle_multiplier=alpha.tolist(),
                               mse=mse(f*alpha-(1+y))))
    return dict(profile_minimum=base.tolist(), as_forecast=metric(p),
                window_reference=metric(q),
                test_fitted_floor=min(candidates,key=lambda e:e['mse']))


def analyze(archive, forecast, result):
    from hashlib import sha256
    raw = Path(forecast).read_bytes()
    if (result['source']!=DATA or sha256(raw).hexdigest()!=result['forecast']):
        raise ValueError('different prediction')
    targets = data(archive,[t+'_'+k for t in (*RAMPS,SWING)
                            for k in ('Angle','Fly','Cluster','DFF')])
    minima = {}
    for protocol in (*RAMPS,SWING):
        vals = np.vstack([low(row['target'][:,:2]) for row in records(targets,protocol)])
        # Use all recorded responses also where the angle field ended early.
        full = low(targets[protocol+'_DFF'].T)
        minima[protocol] = dict(low=float(full.min()),high=float(full.max()),
                                finite_angle_only_range=[float(vals.min()),float(vals.max())])
    trials = []
    for obs,pred in zip(records(targets,SWING),json.loads(raw)['sweep'],strict=True):
        if obs['fly']!=pred['fly']:
            raise ValueError('trial mismatch')
        trials.append(dict(fly=pred['fly'], **{
            name:assess(obs['target'][:,:2],np.asarray(pred['predictions'][name]).T)
            for name in ('static','history')}))
    summary = {}
    for name in ('static','history'):
        d = [t[name] for t in trials]
        losses = {}
        for k in ('as_forecast','window_reference'):
            losses[k] = dict(mean=np.mean([t[k]['mean'] for t in d]).item(),
                             temporal_dc=np.mean([t[k]['temporal_dc'] for t in d]).item(),
                             reversed_better=sum(t[k]['reversed']<t[k]['fixed'] for t in d),
                             optimistic_pair=np.mean([min(t[k]['fixed'],t[k]['reversed'])
                                                      for t in d]).item())
        summary[name] = dict(**losses, test_fitted_pair_floor=float(np.mean(
            [t['test_fitted_floor']['mse'] for t in d])))
    return dict(forecast=result['forecast'], observed_lowest_ten_frame_means=minima,
                summary=summary, trials=trials, use='post-hoc diagnostic only')


if __name__ == '__main__':
    result = analyze(argv[1],argv[2],json.loads(Path(argv[3]).read_text()))
    Path(argv[4]).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['observed_lowest_ten_frame_means'])
    print(result['summary'])
