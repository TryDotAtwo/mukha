"""Measured posture contrasts from the author-supplied per-fly traces.

Usage: python -m simplified_flight.brk_posture SOURCE_FIG4.xlsx INPUTS
INPUTS is the staged MaleCNS input directory used by pitch_session.
No event stimulation, controller fitting or numerical CNS run.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev
import sys

import numpy as np
from openpyxl import load_workbook
import pyarrow.feather as ft
import pyarrow.compute as pc

from .foreleg_readout import inventory, target


SHEET_SHA = '773cd7db5d7ab0de957580e27450d43e88a79d25e767a7b430a0fc7a3145cfe0'
MUSCLE = ('Extensor', 'Flexor', 'AccFlexor-b', 'AccFlexor-a')
CLAMPS = ('Flexed','Extended')


def traces(sheet, hz, on, labels):
    # Sapkal muscleImaging{1,2}P_paper.m. Source numbers are per-fly
    # averages of trial-normalized fluorescence. Never normalize again.
    pre, post = 2*hz, 4*hz
    a,b,c,flies,*data = list(sheet.iter_rows(values_only=True))
    while data and all(x is None for x in data[-1]):
        data.pop()
    if len(data) != pre+post+1 or not 0<on<=post:
        raise ValueError((sheet.title,'frame count',len(data)))
    out = {(arm,pose,muscle):{} for arm in labels for pose in CLAMPS for muscle in MUSCLE}
    arm = pose = muscle = None
    for j, fly in enumerate(flies):
        if a[j] is not None: arm=a[j].strip()
        if b[j] is not None: pose=b[j].strip()
        if c[j] is not None: muscle=c[j].strip()
        col = [r[j] if len(r)>j else None for r in data]
        if fly is None and all(x is None for x in col):
            continue
        key = (arm,pose,muscle)
        if (key not in out or not re.fullmatch('Fly[0-9]+',str(fly)) or fly in out[key]
                or any(type(x) not in (float,int) or not math.isfinite(x) for x in col)):
            raise ValueError((sheet.title,'invalid trace',j+1,key,fly,len(col),
                              sum(x is None for x in col)))
        out[key][fly]=fmean(col[pre:pre+on])-fmean(col[:pre])
    for arm in labels:
        for pose in CLAMPS:
            ids = [set(out[arm,pose,m]) for m in MUSCLE]
            if len(ids[0])<2 or any(x!=ids[0] for x in ids[1:]):
                raise ValueError((sheet.title,'mismatched local fly labels',arm,pose,ids))
    return out


def one_group(values):
    xs=list(values.values())
    mu=fmean(xs)
    total=math.fsum(xs)
    single=[mu]+[(total-x)/(len(xs)-1) for x in xs]
    return dict(n=len(xs),mean=mu,sem=stdev(xs)/math.sqrt(len(xs)),
                omit_zero_or_one=[min(single),max(single)],per_local_fly=values)


def contrast(terms):
    # Exact extrema over the product of per-group deletion choices.
    def extreme(op):
        return math.fsum(op(w*x for x in row['omit_zero_or_one']) for w,row in terms)
    return dict(mean=math.fsum(w*row['mean'] for w,row in terms),
                omit_zero_or_one_per_group=[extreme(min),extreme(max)])


def readout(path):
    if sha256(path.read_bytes()).hexdigest()!=SHEET_SHA:
        raise ValueError("unexpected Sapkal Source Data Fig. 4")
    f=load_workbook(path,read_only=True,data_only=True)
    try:
        ctrl,light,second='Control (1P)','BRK (1P)','BRK (2P)'
        one=traces(f['Figure 4k'],50,80,(ctrl,light))
        two=traces(f['Figure 4l'],6,12,(second,))
    finally:
        f.close()
    result={}
    for m in MUSCLE:
        groups={arm:{p:one_group((one if arm!=second else two)[arm,p,m])
                     for p in CLAMPS} for arm in (ctrl,light,second)}
        def effect(p):
            return [(1,groups[light][p]),(-1,groups[ctrl][p])]
        def diff(arm):
            return [(1,groups[arm]['Flexed']),(-1,groups[arm]['Extended'])]
        adjusted=contrast(diff(light)+[(-w,x) for w,x in diff(ctrl)])
        result[m]=dict(groups=groups,BRK_minus_light_control={p:contrast(effect(p)) for p in CLAMPS},
                       adjusted_flexed_minus_extended=adjusted,
                       one_photon_BRK=contrast(diff(light)),two_photon_BRK=contrast(diff(second)))
    return result


def anatomical(root):
    nodes=ft.read_table(root/'nodes.feather',columns=['compact_index','bodyId','type','synonyms',
                            'somaSide','somaNeuromere','flywireType','mancBodyid'])
    ids=np.load(root/'body_ids.npy')
    idx=nodes['compact_index'].to_numpy()
    if not np.array_equal(np.sort(idx),np.arange(len(ids))) or not np.array_equal(
            ids[idx],nodes['bodyId'].to_numpy()):
        raise ValueError("annotation and graph order disagree")
    rows=nodes.filter(pc.equal(
          nodes['synonyms'],'Sapkal 2024: BRK')).to_pylist()
    if not rows:raise ValueError('BRK annotation missing')
    types=set(r['type'] for r in rows)
    broader=set(int(b) for b,t in zip(ids[idx],nodes['type'].to_pylist()) if t in types)
    broad_extras=sorted(broader-{r['bodyId'] for r in rows})
    motor={}
    for b,r in inventory().items():
        label=r['source_type_label']
        if label not in ('Ti extensor MN','Ti flexor MN','Acc. ti flexor MN') or r['somaSide']!='L':
            continue
        if int(ids[int(r['graph_index'])])!=b:raise ValueError('motor index mismatch')
        motor.setdefault(label,[]).append(dict(id=b,exit=r['exitNerve'],channel=target(r,'nerve')))
    return dict(nodes=len(ids),BRK=rows,additional_if_selected_by_type=broad_extras,
                left_front_candidates=motor)


if __name__=='__main__':
    book,root=map(Path,sys.argv[1:])
    result=dict(doi='10.1038/s41586-024-07854-7',sheet_sha256=SHEET_SHA,
                scope='per-fly mean deltaF/F on minus pre, left foreleg under clamp',
                figure_4k=dict(hz=50,pre=100,on=80),figure_4l=dict(hz=6,pre=12,on=12),
                anatomy=anatomical(root),measurements=readout(book),between_group_ids_known=False,
                assigned_motor_force=False,neural_simulation=False)
    print(json.dumps(result,indent=2,allow_nan=False))
