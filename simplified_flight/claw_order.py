"""Trajectory-order witnesses for one and two positive low-pass stages.

All alignments and windows are fixed by a recorded trajectory, the
protocol and the five steady frames of Fig. 5D. No response threshold
is estimated from the data.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from .claw_history import DATA, NAME, MID, pairs


def frontier(rows):
    """All nondominated (tracking error, required response error) pairs."""
    good = []
    best = 0.
    for r in sorted(rows, key=lambda x:(-x['deg'], -x['response'])):
        if r['response'] > best:
            good.append(r)
            best = r['response']
    return good


def witnesses(x, y, a, b, stop):
    # Align by lag to the steepest differences in recorded angles.
    width = len(a)
    start = min(int(a[0]), int(b[0]))
    ix = int(a[0])-start
    jx = int(b[0])-start
    aa = x[ix:a[-1]+1]
    bb = x[jx:b[-1]+1]
    guard = np.minimum(aa, (bb-aa)/2)
    if not np.isfinite(guard).all():
        raise ValueError('unmeasured angle in witness path')
    slack = np.minimum.accumulate(guard[::-1])[::-1]
    diff = y[ix:a[-1]+1]-y[jx:b[-1]+1]
    m = np.convolve(diff, np.ones(width)/width, mode='valid')
    if len(m)!=start+1:
        raise ValueError('inconsistent timing')
    u = float(m[start])
    one, two = [], []
    # S, T, U can have gaps but never intersect within a passage.
    for t in range(start-width, -1, -1):
        if slack[t]<0:
            break
        mid = float(m[t])
        common = dict(stop=int(stop), T=mid, U=u, width=width,
                      T_first_frames=[ix+t,jx+t], U_first_frames=[ix+start,jx+start])
        r = min(u/2,(u-mid)/4)
        if r>0:
            one.append(dict(deg=float(slack[t]),response=r,**common))
        if mid>=0 or u<=0:
            continue
        for s in range(t-width,-1,-1):
            if slack[s]<0:
                break
            early = float(m[s])
            r = min(-mid/2,(early-mid)/4,u/2)
            if r>0:
                two.append(dict(deg=float(slack[s]),response=r,S=early,
                                S_first_frames=[ix+s,jx+s],**common))
    return frontier(one), frontier(two)


def analyze(archive, summary):
    raw = Path(archive).read_bytes()
    if sha256(raw).hexdigest()!=DATA or summary['source']!=DATA:
        raise ValueError('incompatible measurements')
    with ZipFile(BytesIO(raw)) as z:
        mat = loadmat(BytesIO(z.read(NAME)),simplify_cells=True)
    out = dict(source=DATA, preferred_midpoint=MID,
               coordinate='extension positive for extend, flexion positive for flex',
               scope='necessary lower error, given angle order, within each row',
               response='fraction of measured peak, strict upper limit on error for exclusion',
               deg='inclusive sufficient angular precision per tracked sample in degrees',
               frames='zero based, active then opposite, stop indexes count from low angle',
               orders={})
    for order, parts in summary['orders'].items():
        first = -1 if order=='FlexFirst' else 1
        base = 'RampAndHold_'+order+'_'
        result = out['orders'][order] = {}
        for label, branch in parts.items():
            sign = 1 if label=='extend' else -1
            flies = result[label] = []
            for fly in branch['flies']:
                i = fly['source_row']
                if (mat[base+'Fly'][i]!=fly['fly'] or
                        mat[base+'Cluster'][i]!=fly['cluster']):
                    raise ValueError('source row changed')
                x = sign*(mat[base+'Angle'][i]-MID)
                y = mat[base+'DFF'][i]
                y = y/y.max()
                item = dict(fly=fly['fly'], source_row=i, readouts={})
                flies.append(item)
                for shift in (-1,0,1):
                    flex, ext = pairs(np.array(fly['steps']),first,shift)
                    a,b = (ext,flex) if sign>0 else (flex,ext)
                    one, two = [], []
                    for k,(aa,bb) in enumerate(zip(a,b)):
                        p,q = witnesses(x,y,aa,bb,k)
                        one.extend(p)
                        two.extend(q)
                    item['readouts'][shift] = dict(one=frontier(one),two=frontier(two))
    return out


if __name__ == '__main__':
    result = analyze(argv[1], json.loads(Path(argv[2]).read_text()))
    Path(argv[3]).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for order, parts in result['orders'].items():
        for label, flies in parts.items():
            for k in ('one','two'):
                sets = [{f['fly'] for f in flies if f['readouts'][s][k]} for s in (-1,0,1)]
                stable = set.intersection(*sets)
                best = [f['readouts'][0][k][-1] for f in flies if f['readouts'][0][k]]
                print(order,label,k,[len(u) for u in sets],'all',len(stable),
                      'max errors',[(round(z['response'],5),round(z['deg'],5)) for z in best])
