"""Passive moments at actual loaded T1 angles, no new motor commands."""
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .foreleg_census import MECHANICAL
from .t1_passive import angle_probe

# Reported extent on either side of the rest position, manuscript Discussion.
EXTENT_DEG=40.


def spring(theta,source):
    angles=source['angle_deg']
    k=source['stiffness_mNm_per_deg']
    left,right=angles['lower']['range'][0],angles['upper']['range'][1]
    lo,hi=max(left,theta-EXTENT_DEG),min(right,theta+EXTENT_DEG)
    delta=angles['median']['value']-theta
    result=dict(full_domain=lo==left and hi==right,
          table_median_nNm=source['table_mNm_per_deg']*1.e6*delta if abs(delta)<=EXTENT_DEG else None)
    if lo>hi:
        return dict(result,interval_nNm=None)
    torques=[unit*1.e6*(rest-theta) for unit,rest in product(
        (k['lower']['range'][0],k['upper']['range'][1]),(lo,hi))]
    return dict(result,interval_nNm=[min(torques),max(torques)])


def check(src,root):
    previous=json.loads(Path('reports/t1_passive.json').read_text())
    source=previous['measurement']
    if sha256(src.read_bytes()).hexdigest()!=MECHANICAL[1]:
        raise ValueError('wrong mechanical history')
    at,config=angle_probe(root)
    if config['body']!=previous['body']:
        raise ValueError('incompatible passive probe')
    def measure(opening):
        forward=180.-opening
        q=at(forward,False,0.)
        # Express both alternatives in the same opening coordinate.
        a=spring(forward,source)
        if a['interval_nNm'] is not None:
            a['interval_nNm']=[-x for x in a['interval_nNm'][::-1]]
        if a['table_median_nNm'] is not None:
            a['table_median_nNm']*=-1.
        return dict(opening_deg=opening,model_nNm=-q['internal_nNm'] if q['supported'] else None,
                    forward=a,opening=spring(opening,source))
    records={}
    with ZipFile(src) as z:
        meta=json.loads(z.read('mirrored-foreleg/muscle.json'))
        with np.load(BytesIO(z.read('mirrored-foreleg/muscle.npz')),allow_pickle=False) as poses:
            for trial,row in meta['cases'].items():
                if not trial.endswith('_linked'):
                    continue
                for condition in ('silent','recorded'):
                    key=trial+'_'+condition
                    data=poses[key+'_body']
                    if not np.isfinite(data).all():
                        raise ValueError('nonfinite contact or angle')
                    angles=np.degrees(data[:,3])
                    group=records[key]=dict(pose=row['angle_deg'],faces={})
                    for face,col in [('front',4),('rear',5)]:
                        indices=np.flatnonzero(data[:,col]>0.)
                        item=group['faces'][face]=dict(samples=len(indices))
                        if not len(indices):
                            continue
                        angles_here=angles[indices]
                        selected=dict(first=indices[0],peak=indices[np.argmax(data[indices,col])],
                                      low=indices[np.argmin(angles_here)],high=indices[np.argmax(angles_here)])
                        item['observations']={name:dict(tick=int(data[i,0]),force=float(data[i,col]),
                              **measure(float(angles[i]))) for name,i in selected.items()}
    if not records or not any(v['samples'] for d in records.values() for v in d['faces'].values()):
        raise ValueError('no loaded records')
    return dict(archive=MECHANICAL,passive_probe=config['body'],poses=records,
             torque_coordinate='opening',static_only=True,flight_recomputed=False)


if __name__=='__main__':
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
