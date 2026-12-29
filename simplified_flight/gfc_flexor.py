"""Transfer the anatomical GFC4 observation without reference to task success."""
from collections import defaultdict
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

from .foreleg_readout import inventory,target
from .visual_contact_access import read_inputs
from .vs_visual_population import Anatomy,GRAPH_ID

PRIMARY='Ti flexor MN'
CHANNELS=('GFC4','GFC2')


def geometry(folder, body):
    path=folder/f'{body}.swc'
    meta=json.loads(path.with_suffix('.swc.json').read_text())
    raw=path.read_bytes()
    if meta['b']!=body or sha256(raw).hexdigest()!=meta['sha256']:
        raise ValueError('skeleton input changed')
    arr=np.loadtxt(io.BytesIO(raw),ndmin=2)
    if arr.shape[1]!=7 or not np.isfinite(arr).all():
        raise ValueError('not a numeric SWC')
    k=arr[:,0].astype(np.int64)
    p=arr[:,6].astype(np.int64)
    if len(set(k))!=len(k) or not np.array_equal(k,arr[:,0]) or not np.array_equal(p,arr[:,6]):
        raise ValueError('invalid SWC indices')
    index={x:i for i,x in enumerate(k)}
    child=np.flatnonzero(p!=-1)
    parent=np.array([index[parent_id] for parent_id in p[child]],np.intp)
    if not len(parent) or len(child)==len(p) or (parent==child).any():
        raise ValueError('invalid roots or parents')
    length=np.linalg.norm(arr[parent,2:5]-arr[child,2:5],axis=1)
    radii=arr[:,5]
    a,b=radii[child],radii[parent]
    volume=None
    if radii.min()>0 and radii.max()!=radii.min():
        volume=float(math.pi/3*np.sum(length*(a*a+a*b+b*b)))
    return dict(source=meta,roots=len(k)-len(child),nodes=len(k),length=float(length.sum()),
                r_range=[float(radii.min()),float(radii.max())],frustum_volume=volume)


def comparison(a,motors,sources,histories,folder):
    results={}
    for b in motors:
        edges=a.inputs(b)
        geometry_row=geometry(folder,b)
        totals={name:[sum(n for pre,_,n in edges if pre==g) for g in ids]
                for name,ids in sources.items()}
        results[b]=dict(weights=totals,all_incoming_contacts=sum(n for _,_,n in edges),
              all_incoming_pairs=len(edges),activity=[len(r.get(b,())) for r in histories],
              skeleton=geometry_row)
    if not results:raise ValueError('missing muscle candidates')
    counts=np.asarray([v['weights']['GFC4'] for v in results.values()])
    # The extremal points of the activity simplex are single-source inputs.
    best=counts.max(axis=0)
    active=best>0
    leaders=[b for b,y in zip(motors,counts) if np.all(y==best)] if active.any() else []
    def maxima(table):
        if any(x is None for x in table.values()):return None
        return sorted(b for b,x in table.items() if x==max(table.values()))
    return dict(candidates=results,receives_any=[b for b,y in zip(motors,counts) if y.any()],
        weak_leaders_all_nonnegative_source_mixtures=leaders,
        ties_per_source={g:[b for b,y in zip(motors,counts) if y[j]==best[j]]
                         for j,g in enumerate(sources['GFC4'])},
        most_incoming=maxima({b:v['all_incoming_contacts'] for b,v in results.items()}),
        longest=maxima({b:v['skeleton']['length'] for b,v in results.items()}),
        largest_frustum=maxima({b:v['skeleton']['frustum_volume'] for b,v in results.items()}))


def measure(root,stash,folder):
    a=Anatomy(root,root/'status.csv')
    rows=inventory()
    src={kind:sorted(b for b,t in a.kind.items() if t==kind) for kind in CHANNELS}
    if not all(src.values()):raise ValueError('missing labelled interneurons')
    neg,pos,history,_=read_inputs(stash)
    edges=[]
    by_side=defaultdict(list)
    for b,row in sorted(rows.items()):
        if (int(row['graph_index'])!=a.lookup[b] or (a.kind[b] or '')!=row['source_type_label']):
            raise ValueError(('different motor row',b))
        if row['source_type_label']==PRIMARY and row['somaNeuromere']=='T1':
            by_side[row['somaSide']].append(b)
        for pre,e,n in a.inputs(b):
            which=a.kind[pre]
            if which in src:
                edges.append(dict(source=pre,source_type=which,side=a.side[pre],target=b,
                    target_side=row['somaSide'],label=row['source_type_label'],
                    contacts=n,edge=e,channel=target(row,'nerve')))
    sides={k:comparison(a,v,src,history,folder) for k,v in by_side.items()}
    return dict(graph=GRAPH_ID,size=len(a.ids),pairs=len(a.src),front_candidates=len(rows),
      source_order=src,source_spikes={g:[len(r.get(g,())) for r in history] for q in src.values() for g in q},
      recorded_degrees=[neg['angle_deg'],pos['angle_deg']],all_GFC4_GFC2_to_front=edges,
      primary_by_candidate_side=sides,units='native SWC lengths, volume in their cubes',
      activity_scope='archived untrained point APL, minus then plus',
      biological_unit_identity_proven=False,motor_mapping_changed=False)


if __name__=='__main__':
    print(json.dumps(measure(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
