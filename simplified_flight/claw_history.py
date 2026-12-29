"""Direction contrast on actual passive T1 X-branch histories, in measurement space."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

DATA = '31565245097ca8a9f572555aa32e7f20052ac2a1cd9dcc45ce1803c7858973d2'
NAME = 'R73D10_GCaMP6f_XBranch.mat'
FPS, HOLD = 8.01, 3.
STEPS = (180-18)//18  # one sweep, see Mamiya Fig. 5
MID = 90.             # camera in the Mamiya preparation
ON, OFF = .03, .30    # Dallmann observation kernel, seconds


def motion(x, first):
    """Maximum signed change over ordered, physically separated steps.

    The steepest frame difference can fall on either side of a ramp,
    which lasts less than one frame. Discount a frame at each end of
    the intervening hold when enforcing disjoint transition locations.
    """
    end = np.flatnonzero(np.isfinite(x))[-1]+1
    if not np.isfinite(x[:end]).all():
        raise ValueError('internal gap in the tracked angle')
    dx = np.diff(x[:end])
    spacing = int(np.floor(FPS*HOLD))-2
    signs = np.repeat([first, -first], STEPS)
    score = dx*signs[0]
    prev = []
    for s in signs[1:]:
        best = np.maximum.accumulate(score)
        ix = np.maximum.accumulate(np.where(best == score, np.arange(len(dx)), -1))
        prev.append(ix)
        score = np.pad(best[:-spacing], (spacing, 0), constant_values=-np.inf)+dx*s
    if not np.isfinite(score.max()):
        raise ValueError('no compatible sweep')
    jumps = [int(score.argmax())]
    for p in reversed(prev):
        jumps.append(int(p[jumps[-1]-spacing]))
    jumps = np.array(jumps[::-1])
    if np.any(dx[jumps]*signs<=0):
        raise ValueError('protocol and measured steps disagree')
    return jumps


def kernel(n):
    # Published MATLAB uses linspace up to N/sr inclusive.
    t = np.linspace(0, n/FPS, n)
    w = np.exp(-t/OFF) - np.exp(-t/ON)
    return w/w.sum()


def pairs(jumps, first, shift):
    # A transition marked i is the difference frame i to i+1.
    # The shaded steady readout is centred 6.5 ... 2.5 samples before it.
    frames = jumps[1:, None]+np.arange(-6,-1)+shift
    if np.any(frames[:,0]<=jumps[:-1]+1) or np.any(frames[:,-1]>=jumps[1:]):
        raise ValueError('endpoint hits the transition')
    fwd, back = frames[:STEPS-1], frames[STEPS:][::-1]
    # Sorted by nominal degrees for either order.
    return (fwd[::-1], back[::-1]) if first < 0 else (back, fwd)


def prefixes(a, b, weights):
    key, rev = np.unique(np.r_[a,b], return_inverse=True)
    mass = np.bincount(rev, np.r_[weights,-weights])
    return key, np.cumsum(mass)[:-1]


def contrast_limits(x, w, a, b, sign):
    """Absolute Lipschitz bound and one-sided monotone bound for the mean."""
    i = a.reshape(-1,1)
    j = b.reshape(-1,1)
    lag = np.arange(len(x))[None,:]
    known = lag <= np.minimum(i, j)
    weights = np.broadcast_to(w/len(i), known.shape)
    tail = float(weights[~known].sum())
    aa, bb = x[(i-lag)[known]], x[(j-lag)[known]]
    ww = weights[known]
    key, cum = prefixes(aa, bb, ww)
    cost = float(np.abs(cum) @ np.diff(key))
    # In this coordinate the hypothesized response is increasing.
    aa, bb = sign*(aa-MID), sign*(bb-MID)
    valid = np.minimum(aa,bb) >= 0
    free = tail + float(ww[~valid].sum())
    _, cum = prefixes(aa[valid], bb[valid], ww[valid])
    upper = max(0., float((-cum).max(initial=0.)))
    lower = min(0., float((-cum).min(initial=0.)))
    return dict(transport_degree=cost, unknown_prior_mass=tail,
                monotone_unrestricted_mass=free,
                monotone_coefficient_bounds=[lower-free, upper+free])


def measure(x, y, w, a, b, sign):
    da, db = x[a].mean(axis=1), x[b].mean(axis=1)
    va, vb = y[a].mean(axis=1), y[b].mean(axis=1)
    if not (np.all(np.diff(da)>0) and np.all(np.diff(db)>0)):
        raise ValueError('nonmonotonic tracking across stops')
    preferred = np.minimum(sign*(da-MID), sign*(db-MID))>0
    if not preferred.any():
        raise ValueError('no interior stop on preferred side')
    grid = np.arange(0,181,5)
    terms = [np.interp(grid, d, v, left=np.nan, right=np.nan)
             for d,v in ((da,va), (db,vb))]
    rows = []
    for k in range(len(a)):
        rows.append(dict(active_angle=float(da[k]), opposite_angle=float(db[k]),
                         active_minus_opposite=float(va[k]-vb[k]),
                         preferred=bool(preferred[k]),
                         **contrast_limits(x,w,a[k],b[k],sign)))
    return dict(stops=rows, preferred_delta=float((va-vb)[preferred].mean()),
                **contrast_limits(x,w,a[preferred],b[preferred],sign),
                grid={int(q):float(v) for q,v in zip(grid,terms[0]-terms[1])
                      if np.isfinite(v)})


def summarize(rows, sign):
    degrees = sorted(set.intersection(*(set(r['grid']) for r in rows)))
    grid = {q:np.array([r['grid'][q] for r in rows]) for q in degrees}
    preferred = [q for q in degrees if sign*(q-MID)>0]
    if not preferred:
        raise ValueError('no common measured angular range')
    d = np.array([r['preferred_delta'] for r in rows])
    g = np.mean([grid[q] for q in preferred], axis=0)
    info = lambda a:dict(mean=float(a.mean()), positive=int((a>0).sum()),
                         low=float(a.min()), high=float(a.max()))
    w = np.mean([r['transport_degree'] for r in rows])
    t = np.mean([r['unknown_prior_mass'] for r in rows])
    lo, hi = np.mean([r['monotone_coefficient_bounds'] for r in rows], axis=0)
    return dict(n=len(d), stops=info(d), preferred_grid=info(g),
                common_grid={k:info(u) for k,u in grid.items()},
                preferred_stops_W_deg=float(w), unmatched_mass=float(t),
                monotone_coefficient_bounds=[float(lo),float(hi)],
                fly_deltas_on_preferred_grid=g.tolist())


def analyze(archive):
    raw = Path(archive).read_bytes()
    if sha256(raw).hexdigest()!=DATA:
        raise ValueError('unrecognized archive')
    with ZipFile(BytesIO(raw)) as z:
        mat = loadmat(BytesIO(z.read(NAME)),simplify_cells=True)
    out = dict(source=DATA, member=NAME, frames_per_s=FPS, sweep_steps=STEPS,
               sampling='angle and DFF per frame, peak-normalized independently in each row',
               choice='opposite directional history at all complete interior stops',
               observer_approximation='sampled, instantaneous angle-only, then Dallmann kernel',
               orders={})
    for order, first in (('FlexFirst', -1), ('ExtFirst', 1)):
        base = 'RampAndHold_'+order+'_'
        angles, response, flies, ids = [mat[base+s] for s in ('Angle','DFF','Fly','Cluster')]
        if not np.isfinite(response).all() or response.shape!=angles.shape:
            raise ValueError('missing or incompatible observation')
        w = kernel(angles.shape[1])
        parts = {s:[] for s in (-1,1)}
        for fly in np.unique(flies):
            ix = np.flatnonzero(flies==fly)
            if sorted(ids[ix].tolist())!=[1,2]:
                raise ValueError('expected two X clusters')
            x = angles[ix[0]]
            if not np.array_equal(angles[ix[1]], x, equal_nan=True):
                raise ValueError('angle clock mismatch between clusters')
            jumps = motion(x, first)
            for i in ix:
                sign = 1 if ids[i]==1 else -1  # recorded X row polarity table
                y = response[i]/response[i].max()
                scans = {}
                for shift in (-1,0,1):
                    flex, ext = pairs(jumps, first, shift)
                    a,b = (ext,flex) if sign>0 else (flex,ext)
                    if not np.isfinite(x[:max(a.max(),b.max())+1]).all():
                        raise ValueError('incomplete angle history')
                    scans[shift] = measure(x, y, w, a, b, sign)
                parts[sign].append(dict(fly=int(fly), cluster=int(ids[i]),
                                        source_row=int(i), steps=jumps.tolist(), scans=scans))
        out['orders'][order] = {
            label:dict(flies=parts[sign],
                       summary={s:summarize([f['scans'][s] for f in parts[sign]], sign)
                                for s in (-1,0,1)})
            for label, sign in (('flex',-1),('extend',1))}
    return out


if __name__ == '__main__':
    result = analyze(argv[1])
    Path(argv[2]).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for order, parts in result['orders'].items():
        for label, part in parts.items():
            for shift, s in part['summary'].items():
                print(order, label, shift,
                      *[(round(s[k]['mean'],5),s[k]['positive']) for k in
                        ('stops','preferred_grid')],
                      'W',round(s['preferred_stops_W_deg'],5),
                      'T',s['unmatched_mass'],'mono',s['monotone_coefficient_bounds'],
                      'grid',min(s['common_grid']),max(s['common_grid']))
