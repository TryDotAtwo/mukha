"""Fit only the archived X ramps. Write causal predictions before swing scoring."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from .claw_history import DATA, NAME, MID, FPS, ON, OFF
from .claw_calcium import ClawCalcium, CalciumProfile

RAMPS = ('RampAndHold_FlexFirst','RampAndHold_ExtFirst')
SWING = 'Swing_FlexFirst'
LABELS = ('extend','flex')


def data(path, names):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest()!=DATA:
        raise ValueError('different source archive')
    with ZipFile(BytesIO(raw)) as z:
        return loadmat(BytesIO(z.read(NAME)),variable_names=names,simplify_cells=True)


def records(mat, name, *, targets=True):
    keys = ['Angle','Fly','Cluster']+(['DFF'] if targets else [])
    angles, ids, labels, *y = (mat[name+'_'+k] for k in keys)
    for fly in np.unique(ids):
        ix = np.where(ids==fly)[0]
        ij = ix[np.argsort(labels[ix])]
        if labels[ij].tolist()!=[1,2]:
            raise ValueError('incompatible recording clusters')
        a,b = angles[ij]
        if not np.array_equal(a,b,equal_nan=True):
            raise ValueError('cluster clocks disagree')
        n = np.flatnonzero(np.isfinite(a))[-1]+1
        if not np.isfinite(a[:n]).all() or (name==SWING and n!=len(a)):
            raise ValueError('missing angle within the prediction interval')
        row = dict(fly=int(fly), order=name, angle=a[:n], missing=int(len(a)-n))
        if targets:
            yy = y[0][ij,:n]
            if not np.isfinite(yy).all():
                raise ValueError('missing observation')
            row['target'] = np.c_[yy.T,yy.mean(axis=0)]
        yield row


def observe(profile, angle):
    model = ClawCalcium(profile)
    return np.array([model.step(i,degrees) for i,degrees in enumerate(angle)])


def profile(branch, rho=0., offset=0., position=1., history=0.):
    return CalciumProfile(branch,FPS,ON,OFF,MID,rho,offset,position,history)


def pool(blocks):
    # Equal recording weight independent of record length.
    return np.concatenate([block / np.sqrt(len(block)) for block in blocks])


def persistence(U, Y):
    # y[t] = rho*y[t-1] + p + q*u[t] + r*diff(u)[t]. Partial regression
    # prevents the position response itself from fixing the history scale.
    X = pool([np.c_[np.ones(len(u)-1),u[1:],np.diff(u)] for u in U])
    Z = pool([np.c_[y[:-1],y[1:]] for y in Y])
    prev, now = (Z-X@np.linalg.lstsq(X,Z,rcond=None)[0]).T
    if prev@prev==0:
        raise ValueError('history pole not estimable')
    raw = float((prev@now)/(prev@prev))
    return float(np.clip(raw,0,1)), raw


def regress(features, Y):
    # An unrestricted affine baseline and up to two nonnegative drives.
    x = pool([np.column_stack([np.ones(len(y))]+[g[i] for g in features])
              for i,y in enumerate(Y)])
    target = pool(Y)
    fits = []
    for mask in range(1<<len(features)):
        columns = [0]+[k+1 for k in range(len(features)) if mask & (1<<k)]
        c = np.zeros(x.shape[1])
        c[columns] = np.linalg.lstsq(x[:,columns],target,rcond=None)[0]
        if np.all(c[1:]>=0):
            residual = target-x@c
            fits.append((float(residual@residual)/len(Y),c.tolist()))
    return min(fits, key=lambda p:p[0])


def calibration(ramps):
    models, fits = {}, {}
    for j,branch in enumerate((*LABELS,'combined')):
        Y = [r['target'][:,j] for r in ramps]
        U = [observe(profile(branch),r['angle']) for r in ramps]
        loss, (a,b) = regress([U],Y)
        static = profile(branch,offset=a,position=b)
        fits[branch] = dict(static_mse=loss)
        if branch=='combined':
            models['polynomial'] = [static]
            models['constant'] = [profile(branch,position=0.,
                                         offset=float(np.mean([y.mean() for y in Y])))]
            continue
        rho, raw = persistence(U,Y)
        hint = profile(branch,rho,position=0.,history=1.)
        H = [observe(hint,r['angle']) for r in ramps]
        loss, (a,b,c) = regress([U,H],Y)
        models.setdefault('static',[]).append(static)
        models.setdefault('history',[]).append(profile(branch,rho,a,b,c))
        fits[branch].update(history_mse=loss,unprojected_pole=raw)
    return models,fits


def predict(path):
    fields = ('Fly','Cluster','Angle','DFF')
    names = [r+'_'+f for r in RAMPS for f in fields]+[SWING+'_'+f for f in fields if f!='DFF']
    mat = data(path, names)
    if SWING+'_DFF' in mat:
        raise ValueError('assessment response included in calibration')
    rows = [row for r in RAMPS for row in records(mat,r)]
    models, fits = calibration(rows)
    predictions = []
    for row in records(mat,SWING,targets=False):
        angle = row['angle']
        traces = {name:[observe(m,angle).tolist() for m in ms] for name,ms in models.items()}
        predictions.append(dict(fly=row['fly'], predictions=traces))
    return dict(source=DATA, member=NAME, responses_in_fit=list(RAMPS),
                assessment_angle=SWING, rows=len(rows),
                missing_angles=sum(2*r['missing'] for r in rows),
                fits=fits, profiles={n:[asdict(p) for p in ps] for n,ps in models.items()},
                sweep=predictions)


if __name__ == '__main__':
    result = predict(argv[1])
    payload = (json.dumps(result,allow_nan=False,indent=2)+'\n').encode()
    with open(argv[2],'xb') as f:
        f.write(payload)
    print(result['fits'], result['profiles']['history'])
    print('swing frames',sum(len(r['predictions']['history'][0]) for r in result['sweep']))
    print('forecast',sha256(payload).hexdigest())
