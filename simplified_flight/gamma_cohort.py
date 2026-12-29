"""Reconstruct the paired CS bias at gamma1 from detected 1-kHz peaks.

No model parameters are estimated. File labels establish pairing within
a cell-type panel, not across the two populations.
"""
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat

from .teacher_spike_windows import ASSIGNMENT,RAW
from .teacher_baseline import FILES,DURATION_S

SOURCE='ed6d0b1ef652ab2d06278e1d51781951becbb58909df627bf2654218d8adc82a'
STAGES=('Pre','Mid','5min','1hr')


def checked(root,n,want):
    p=root/(f'41586_2024_7819_MOESM{n}_ESM.xlsx' if n else 'Figure3.zip')
    with p.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!=want:
            raise ValueError(p)
    return p


def block(path,sheet,label,roles):
    wb=load_workbook(path,data_only=True,read_only=True)
    rows=list(wb[sheet].values)
    wb.close()
    if label not in rows[0][0]:
        raise ValueError('panel label')
    data=rows[3:next(i for i,r in enumerate(rows) if r[0]=='AVG')]
    n=len(STAGES)
    hdr=rows[2][1:1+n*len(roles)]
    for j,r in enumerate(roles):
        if r not in rows[1][1+n*j]:
            raise ValueError(('role',r,rows[1][1+n*j]))
        hs=tuple(hdr[j*n:j*n+n])
        if hs!=STAGES and not (roles[j]=='bias' and label.startswith('MBON')
                              and hs==('Pre','Mid','6x','1hr')):
            raise ValueError(('stage',hs))
    results={}
    for i,r in enumerate(data,1):
        if r[0]!=f'Fly#-{i}':
            raise ValueError(('unmatched row',r[0]))
        arr=np.asarray(r[1:len(hdr)+1],float).reshape(len(roles),n)
        if not np.isfinite(arr).all():
            raise ValueError('missing rate')
        results[f'Fly{i:02d}']=arr
    return results,hdr


def summary(values):
    v=np.asarray(values,float)
    mean=float(v.mean())
    omit=(v.sum()-v)/(len(v)-1)
    return dict(n=len(v),mean=mean,sem=float(v.std(ddof=1)/np.sqrt(len(v))),
                min_leave_one=float(omit.min()),max_leave_one=float(omit.max()),
                negative=int(np.sum(v<0)),zero=int(np.sum(v==0)),positive=int(np.sum(v>0)))


def peaks_ms(z,panel,cell,line,fly,stage,odor):
    part=STAGES.index(stage)+1
    path=(f'Figure3/Panel {panel}/Imaging{part}-{stage}/'
          f'{cell}_{fly}_{line},pAce_CS{odor}_{stage}.mat')
    m=loadmat(BytesIO(z.read(path)),variable_names=['imagingRate','t','DetectedSpikes'],
              simplify_cells=True)
    peaks=np.atleast_1d(m['DetectedSpikes'])
    rate=m['imagingRate']
    size=DURATION_S*rate
    if (rate!=1000 or not np.array_equal(np.rint(m['t']*rate),np.arange(3*size))
            or np.any(peaks!=np.rint(peaks)) or not np.all(np.diff(peaks)>0)
            or not np.all((peaks>=1)&(peaks<=3*size))):
        raise ValueError(('clock',path))
    return peaks.astype(np.int64)-1


def counts(z,panel,cell,line,fly,stage,odor):
    t=peaks_ms(z,panel,cell,line,fly,stage,odor)
    size=int(DURATION_S*1000)
    stop=np.searchsorted(t,2*size)
    baseline=np.searchsorted(t,size+np.arange(-1,2))
    return np.stack([baseline,stop-baseline],axis=-1)


def match(expected,observed,ids):
    delta=np.abs(expected*DURATION_S-observed)
    mismatch=np.rint(expected*DURATION_S)!=observed
    return dict(values=int(delta.size),max_abs_hz=float(np.max(delta)/DURATION_S),
                integer_disagreements=[dict(fly=ids[i],series=int(j),stage=STAGES[t],
                 expected=float(expected[i,j,t]),observed=float(observed[i,j,t]/DURATION_S))
                 for i,j,t in np.argwhere(mismatch)])


def analysis(root,z,role):
    panel,cell,line,_=ASSIGNMENT[role]
    num,sheet,label,digest=FILES[role]
    bases,_=block(checked(root,num,digest),sheet,label,['Before CS+','Before CS–'])
    ref,hdr=block(checked(root,8,SOURCE),'Panel '+panel,label,['CS+','CS-','bias'])
    if ref.keys()!=bases.keys():
        raise ValueError('paired IDs')
    ids=sorted(ref)
    raw=np.array([[[counts(z,panel,cell,line,fly,t,s) for t in STAGES] for s in '+-'] for fly in ids])
    bg=raw[...,0]
    total=raw[...,1]
    r=total-bg
    def bias(x):
        contrast=x[:,0]-x[:,1]
        return contrast-contrast[:,0:1]
    b=bias(r)
    ref_values=np.stack([ref[i] for i in ids])
    tests=dict(baseline=match(np.stack([bases[i] for i in ids]),bg[...,1],ids),
               response=match(ref_values[:,:2],r[...,1],ids),
               bias=match(ref_values[:,2:3],b[:,None,:,1],ids),
               bias_from_workbook_rates=match(ref_values[:,2:3],
                    np.rint(DURATION_S*bias(ref_values[:,:2]))[:,None,:],ids))
    paired={}
    def per_five_sec(v):return summary(v/DURATION_S)
    for i,t in enumerate(STAGES):
        paired[t]=dict(bias=per_five_sec(b[:,i,1]),
             internal_boundary_minus_one=per_five_sec(b[:,i,0]),
             internal_boundary_plus_one=per_five_sec(b[:,i,2]),
             baseline_bias=per_five_sec(bias(bg)[:,i,1]),
             plus_change=per_five_sec(r[:,0,i,1]-r[:,0,0,1]),
             minus_change=per_five_sec(r[:,1,i,1]-r[:,1,0,1]))
    rows={fly:dict(baseline_Hz=(bg[j,...,1]/DURATION_S).tolist(),
                   on_Hz=(total[j,...,1]/DURATION_S).tolist(),
                   response_Hz=(r[j,...,1]/DURATION_S).tolist(),
                   bias_Hz=(b[j,:,1]/DURATION_S).tolist()) for j,fly in enumerate(ids)}
    return dict(line=line,header=hdr,source_match=tests,
                matched=not any(m['integer_disagreements'] for m in tests.values()),
                observed_Hz=paired,paired_recovery_Hz=per_five_sec(b[:,-1,1]-b[:,-2,1]),flies=rows)


if __name__=='__main__':
    root=Path(sys.argv[1])
    with ZipFile(checked(root,0,RAW)) as z:
        result={s:analysis(root,z,s) for s in ASSIGNMENT}
    print(json.dumps(dict(archive=RAW,source_data=SOURCE,stage_order=STAGES,odor_order=['+','-'],
        panels=result,model_fitted=False,local_storage_identified=False),indent=2,allow_nan=False))
