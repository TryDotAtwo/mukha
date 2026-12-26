"""Where does visible support disappear between the atlas and R1–6?

Compute permissive upper bounds using all original graph contacts into
L1, L2 or L3, including conflicting columns. No replacement neurons.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .column_rays import read_map, SOURCE
from .registered_gaze import project_all, FLOOR_MV
from .retinal_vertical import GRAPH_ID, published, reference, pitch_exposures


def links(anat,root):
    with (root/'status.csv').open() as f:
        status={int(row['r16_body_id']):row['status'] for row in csv.DictReader(f)}
    if set(status)!={x for x,k in anat.kind.items() if k=='R1-R6'}:
        raise ValueError('wrong R1-6 population')
    selected=defaultdict(set)
    for b,k in anat.receptors.items():
        selected[k].add(b)
    # Do not assert that an unassigned L cell lacks input. Count it separately.
    by_column=defaultdict(list)
    missing=Counter()
    for body,family in anat.kind.items():
        if family not in ('L1','L2','L3'):
            continue
        col=anat.hexes[body]
        if col is None:
            missing[family]+=1
            continue
        for src,edge,n in anat.inputs(body):
            if src in status:
                by_column[col].append((src,body,edge,n,family,status[src]))
    return selected,by_column,dict(missing)


def census(keys,affected,selected,edges):
    def summarize(index):
        columns={keys[i] for i in index}
        direct=set()
        eligible=set()
        parents=set()
        every=set()
        sites=0
        reasons=defaultdict(set)
        families=defaultdict(set)
        for col in columns:
            if selected[col]:
                eligible.add(col)
                parents.update(selected[col])
            for src,_,_,n,kind,status in edges[col]:
                direct.add(col)
                sites+=n
                every.add(src)
                families[kind].add(col)
                reasons[status].add(src)
        return dict(columns=len(columns),selected_columns=len(eligible),selected_cells=len(parents),
                    any_direct_columns=len(direct),any_direct_cells=len(every),
                    extra_columns=len(direct-eligible),direct_contacts=sites,
                    columns_per_lamina={k:len(x) for k,x in families.items()},
                    cells_per_status={k:len(x) for k,x in reasons.items()})
    all_cols=summarize(range(len(keys)))
    both=summarize(np.flatnonzero(affected.all(0)))
    either=summarize(np.flatnonzero(affected.any(0)))
    return dict(atlas=all_cols,both=both,either=either)


def run(root,output):
    anatomy,vision,paths,endpoints=published(root)
    opt,_,frames,*_=reference(paths,endpoints)
    scenes=pitch_exposures(opt,frames)
    atlas=project_all(read_map(),vision.image_shape)
    selected,edges,missing=links(anatomy,root)
    output.mkdir(exist_ok=True)
    response={}
    # Store graph pointers only. No atlas coordinates, calibration data or images.
    with (output/'anchor_edges.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['side','r16','lamina','edge','contacts','type','assignment',
                    'positive_motion','negative_motion','on_assigned_column'])
        for side,attr in [('L','left_rgb'),('R','right_rgb')]:
            keys,_,sampler=atlas[side]
            samples=np.array([[sampler.sample(getattr(f,attr)) for f in seq] for seq in scenes])
            signal=vision.drive_max_mv*opt['projector']['contrast_gain']*(samples[1:]-samples[0])
            hits=np.max(abs(signal),axis=1)>FLOOR_MV
            response[side]=census(keys,hits,selected,edges)
            for i,k in enumerate(keys):
                for row in edges[k]:
                    w.writerow([side,*row,*hits[:,i],row[0] in selected[k]])
            print('ANCHORS',side,json.dumps(response[side]))
    result=dict(graph=GRAPH_ID,source=SOURCE,left_right=response,
                unassigned_lamina=missing,condition='imposed pitch from original camera',
                floor_mv=FLOOR_MV,allow_ambiguous_as_upper_only=True,
                altered_responses=False,changed_edges=0)
    (output/'anchors.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
