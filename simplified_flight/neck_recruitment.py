"""Exact spike and integrated-impulse constraints on two archived closed loops.

Anatomical eligibility is determined before the spikes are opened. A pair
cannot be assigned to a joint by choosing a successful trajectory.
"""
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .pitch_crossed import SUSTAINED,GRAPH_ID,DT_MS
from .vertical_archives import read_archive


FAMILIES=('ADNM2 MN','FNM2')


def cone_test(prefixes):
    # (minus,plus) plane of integrated R-L for a common causal impulse.
    # A normalized nonnegative kernel places the pair in the convex hull
    # of the cumulative prefixes (including the possible unobserved tail).
    p=set(prefixes)
    if any(x*y<0 for x,y in p):
        return True
    same=[(x,y) for x,y in p if x>=0 and y>=0 and x+y]
    opposite=[(x,y) for x,y in p if x<=0 and y<=0 and x+y]
    # A segment joining noncollinear opposite cones crosses the axes
    # at different weights. Otherwise every mixture stays in xy>=0.
    return any(x*v!=y*u for x,y in same for u,v in opposite)


def constraint(ids,events,n):
    lr=[]
    times={}
    for sign,rows in events.items():
        train={}
        for side,body in ids.items():
            train[side]=rows[rows[:,1]==body,0].tolist()
        times[sign]=train
        lr.append([np.bincount(train[s],minlength=n).cumsum() for s in ('L','R')])
    (l,r),(a,b)=lr
    p=set(zip((r-l).tolist(),(b-a).tolist()))
    p.add((0,0))
    total=[(int(l[-1]),int(r[-1])),(int(a[-1]),int(b[-1]))]
    (lm,rm),(lp,rp)=total
    return dict(ids=ids,events=times,counts_LR=total,
        full_tail_equal_gain_R_minus_L=[rm-lm,rp-lp],
        full_tail_equal_gain_opposition=(rm-lm)*(rp-lp)<0,
        full_tail_exists_fixed_positive_gain_ratio_opposition=rm*lp!=rp*lm,
        through_end_exists_common_nonnegative_kernel_equal_gain_opposition=cone_test(p),
        through_end_equal_gain_prefix_pairs=sorted(p))


def run():
    with Path('reports/malecns_motor_candidates.csv').open(newline='',encoding='utf-8-sig') as f:
        census=[r for r in csv.DictReader(f) if r['subclass']=='nm']
    ids={int(r['bodyId']):r for r in census}
    if not ids or len(ids)!=len(census):raise ValueError('empty or duplicated neck set')
    candidates={}
    for family in FAMILIES:
        matched=[r for r in census if r['source_type_label']==family]
        pair={r['somaSide']:int(r['bodyId']) for r in matched}
        if len(matched)!=2 or set(pair)!={'L','R'}:raise ValueError('not a unique pair')
        candidates[family]=pair
    recordings=[]
    with read_archive(SUSTAINED) as z:
        meta=json.loads(z.read('sustained_manifest.json'))
        for d in meta['members']:
            info=json.loads(z.read(d+'/live.json'))
            if (info['graph']!=GRAPH_ID or info['model']!=meta['point_model'] or
                    info['induction'] or info['spatial_apl'] or info['dt_ms']!=DT_MS):
                raise ValueError('different experiment')
            with np.load(BytesIO(z.read(d+'/live.npz')),allow_pickle=False) as f:
                t=f['events']
            if (not len(t) or t.shape[1]!=2 or t.dtype.kind not in 'iu'
                    or t[:,0].min()<0 or t[:,0].max()>=info['end_tick']):
                raise ValueError('invalid recording')
            q=t[np.isin(t[:,1],list(ids))]
            if len(set(map(tuple,q.tolist())))!=len(q):raise ValueError('duplicate event')
            recordings.append((info['angle_deg'],info['end_tick'],len(t),q))
    recordings.sort(key=lambda x:x[0])
    (lo,n,_,_),(hi,m,_,_)=recordings
    if m!=n or lo>=0 or hi!=-lo:raise ValueError('unmatched starts')
    signs=['minus','plus']
    events=dict(zip(signs,(row[-1] for row in recordings),strict=True))
    grouped={sign:{b:t[t[:,1]==b,0].tolist() for b in ids} for sign,t in events.items()}
    activity={b:dict(family=r['source_type_label'],soma=r['somaSide'],exit=r['exitNerve'],
                     **{s:grouped[s][b] for s in signs}) for b,r in ids.items()}
    result=dict(graph=GRAPH_ID,source=SUSTAINED,profile=meta['point_model'],dt_ms=DT_MS,
                order=signs,end=n,angles=[lo,hi],spikes=[q[2] for q in recordings],
                neck_spikes=[len(t) for t in events.values()],census_size=len(ids),
                active_neck=[sum(bool(entry[s]) for entry in activity.values()) for s in signs],
                same_body_times=grouped['minus']==grouped['plus'],
                same_body_counts=all(len(e['minus'])==len(e['plus']) for e in activity.values()),
                pairs={k:constraint(v,events,n) for k,v in candidates.items()},
                applied_neck_torques_from_spikes=False,physiology_validated=False)
    Path('neck_recruitment.json').write_text(json.dumps(dict(**result,activity=activity),indent=2,allow_nan=False))
    for b,row in activity.items():
        if row['minus'] or row['plus']:
            print('NECK_ACTIVE',b,json.dumps(row))
    print('NECK_RESULT',json.dumps(result,allow_nan=False))


if __name__=='__main__':
    run()
