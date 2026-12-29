"""Unseal one forecast and score recorded swing data without updating any fit."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from sys import argv

import numpy as np

from .claw_history import DATA, NAME
from .claw_calcium import ClawCalcium, CalciumProfile, CalciumState
from .claw_swing_predict import RAMPS, SWING, data, records


def resumed(profile, angles, cut):
    p = CalciumProfile(**profile)
    m = ClawCalcium(p)
    trace = []
    for i,deg in enumerate(angles):
        if i==cut:
            saved = json.loads(json.dumps(asdict(m.state),allow_nan=False))
            saved['profile'] = CalciumProfile(**saved['profile'])
            m = ClawCalcium(p,CalciumState(**saved))
        trace.append(m.step(i,deg))
    return np.array(trace)


def score(path, forecast, expected):
    raw = Path(forecast).read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('prediction changed before scoring')
    z = json.loads(raw)
    if (z['source']!=DATA or z['member']!=NAME or z['responses_in_fit']!=list(RAMPS)
            or z['assessment_angle']!=SWING):
        raise ValueError('incompatible forecast')
    source = data(path,[SWING+'_'+k for k in ('Angle','Fly','Cluster','DFF')])
    losses = []
    same_memory = 0
    for row, trial in zip(records(source,SWING), z['sweep'], strict=True):
        if row['fly']!=trial['fly']:
            raise ValueError('wrong test animal')
        y = row['target']
        values = {}
        for model, traces in trial['predictions'].items():
            p = np.array(traces).T
            mean_error = float(np.mean((p.mean(axis=1)-y[:,2])**2))
            entry = dict(mean=mean_error)
            if model in ('history','static'):
                if p.shape!=(len(y),2):
                    raise ValueError('missing branch prediction')
                fixed = float(np.mean((p-y[:,:2])**2))
                rev = float(np.mean((p[:,::-1]-y[:,:2])**2))
                entry.update(fixed=fixed, reversed=rev, optimistic=min(fixed,rev))
            values[model] = entry
            if model=='history':
                # Exercise state recovery during real movement. Use angle alone
                # to pick the completed sample showing greatest displacement.
                for j,prof in enumerate(z['profiles'][model]):
                    sign = 1 if prof['branch']=='extend' else -1
                    cut = int(np.argmax(sign*np.diff(row['angle'])))+2
                    if cut>=len(y):
                        raise ValueError('no continuation after transition')
                    calc = resumed(prof,row['angle'],cut)
                    if calc.tobytes()!=p[:,j].tobytes():
                        raise ValueError('changed by optical state recovery')
                    same_memory += 1
        losses.append(dict(fly=row['fly'], losses=values))
    scores = {}
    for metric, controls in [('mean',('static','polynomial','constant')),
                             ('fixed',('static',)),('optimistic',('static',))]:
        err = {name:np.array([r['losses'][name][metric] for r in losses])
               for name in ('history',*controls)}
        comp = {}
        for name in controls:
            gain = err[name]-err['history']
            omitted = (gain.sum()-gain)/(len(gain)-1)
            comp[name] = dict(control_minus_history=float(gain.mean()),
                              improved=int(np.sum(gain>0)),
                              leave_one_out=[float(omitted.min()),float(omitted.max())])
        scores[metric] = dict(mse={k:float(a.mean()) for k,a in err.items()}, contrasts=comp)
    diff = [v for e in scores.values() for v in e['contrasts'].values()]
    better = all(c['control_minus_history']>0 for c in diff)
    return dict(source=DATA, forecast=expected, per_fly=losses, summary=scores,
                continuation_bytewise=same_memory,
                all_required_reductions=better,
                robust_to_omitting_one=all(c['leave_one_out'][0]>0 for c in diff),
                scope='population fluorescence under new motion protocol only',
                current_calibrated=False)


if __name__ == '__main__':
    result = score(*argv[1:4])
    with open(argv[4],'x') as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['summary'])
    print('required',result['all_required_reductions'],'stable',result['robust_to_omitting_one'],
          'bytewise',result['continuation_bytewise'])
