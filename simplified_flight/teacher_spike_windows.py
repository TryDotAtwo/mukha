"""Use author-detected peaks in the two pretraining baselines of each fly."""
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat

from .teacher_baseline import DURATION_S, FILES
from .teacher_inputs import records
from .thermal_escape_replay import DT_MS, GRAPH

RAW='978400a3d6058c66db172b5713fce7eee6ec9bee365a7c1b3669071e9dcd760e'
ASSIGNMENT={'PPL101':('e','PPL1-v1','MB502B','teachers'),
            'MBON11':('f','MBON-v1','MB085C','targets')}


def spike_data(root):
    out={}
    source=root/'Figure3.zip'
    with source.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!=RAW:
            raise ValueError('unexpected Huang archive')
    with ZipFile(source) as z:
        for role,(panel,cell,line,_) in ASSIGNMENT.items():
            num,sheet,label,digest=FILES[role]
            p=root/f'41586_2024_7819_MOESM{num}_ESM.xlsx'
            with p.open('rb') as f:
                if file_digest(f,'sha256').hexdigest()!=digest:
                    raise ValueError('unexpected Huang workbook')
            wb=load_workbook(p,data_only=True,read_only=True)
            rows=list(wb[sheet].values)
            wb.close()
            cols=[j for j,x in enumerate(rows[2]) if x=='Pre']
            if label not in rows[0][0] or [rows[1][j] for j in cols]!=[
                    'Before CS+ odor delivery','Before CS– odor delivery']:
                raise ValueError('unknown cell or baseline')
            out[role]={}
            flies=rows[3:next(i for i,r in enumerate(rows) if r[0]=='AVG')]
            for i,r in enumerate(flies,1):
                if r[0]!=f'Fly#-{i}':
                    raise ValueError('fly identifier')
                fly=f'Fly{i:02d}'
                out[role][fly]={}
                for odor,j in zip('+-',cols,strict=True):
                    path=(f'Figure3/Panel {panel}/Imaging1-Pre/'
                          f'{cell}_{fly}_{line},pAce_CS{odor}_Pre.mat')
                    m=loadmat(BytesIO(z.read(path)),simplify_cells=True)
                    rate=m['imagingRate']
                    peaks=np.atleast_1d(m['DetectedSpikes'])
                    if (rate!=1000 or len(m['t'])!=3*DURATION_S*rate or
                        not np.array_equal(np.rint(m['t']*rate),np.arange(len(m['t']))) or
                        np.any(peaks!=np.rint(peaks)) or not np.all(np.diff(peaks)>0)
                        or not np.all((peaks>=1)&(peaks<=len(m['t'])))):
                        raise ValueError(('invalid sample indices',path))
                    # DetectedSpikes are one-based sample numbers.
                    t=peaks.astype(np.int64)-1
                    s=t[t<DURATION_S*rate]
                    if len(s)/DURATION_S!=r[j]:
                        raise ValueError(('mismatch with source data',path,len(s),r[j]))
                    out[role][fly][odor]=s
    return out


def max_count(t,width_ms):
    # A maximum occurs at some spike or the final legal window start.
    if not len(t):
        return 0
    return int(np.max(np.searchsorted(t,t+width_ms,side='left')-np.arange(len(t))))


def shortest(t,n):
    return int(np.min(t[n-1:]-t[:len(t)-n+1])) if len(t)>=n else None


def concentration(samples,n,span_ms):
    per_fly={}
    for fly,by_odor in samples.items():
        fits=[shortest(seq,n) for seq in by_odor.values()]
        per_fly[fly]=min((v for v in fits if v is not None), default=None)
    spans=[x for x in per_fly.values() if x is not None]
    return dict(model_span_ms=span_ms,min_span_ms_by_fly=per_fly,
                min_recorded_ms=min(spans,default=None),
                flies_as_short=sum(v<=span_ms for v in spans),
                flies_as_short_with_one_frame=sum(v<=span_ms+1 for v in spans))


def report(raw,archive):
    rows=records(archive,json.loads(Path('tools/publish/local_session_20261229.json').read_text()))
    prev=json.loads(Path('reports/teacher_baseline.json').read_text())['ambient']
    runs={}
    for mode,row in rows.items():
        ev=row['events']
        spec=row['context']['local']
        runs[mode]=(len(row['volts'])*DT_MS,{
            int(b):(role,int(np.count_nonzero(ev[:,1]==b)),ev[ev[:,1]==b,0])
            for role,(_,_,_,group) in ASSIGNMENT.items() for b in spec[group]})
    roles={b:role for b,(role,_,_) in runs['point'][1].items()}
    for pose,row in prev['observations'].items():
        runs['ambient_'+pose]=(row['duration_ms'],{
             int(b):(roles[int(b)],s['spikes'],None) for b,s in row['cells'].items()})
    data=spike_data(raw)
    reference={}
    comparisons={}
    for mode,(duration,targets) in runs.items():
        if duration!=int(duration) or not 0<duration<=DURATION_S*1000-1:
            raise ValueError('width must fit both comparisons')
        duration=int(duration)
        cells={}
        for b,(role,n,t) in targets.items():
            obs=data[role]
            cell=dict(role=role,spikes=n)
            for extra in (0,1):
                width=duration+extra
                ref=reference.setdefault(role,{})
                if width not in ref:
                    ref[width]={fly:{odor:max_count(x,width) for odor,x in seqs.items()}
                                for fly,seqs in obs.items()}
                maxima=[max(odors.values()) for odors in ref[width].values()]
                cell[str(width)+'ms']=dict(empirical_max=max(maxima),
                              flies_reaching_count=sum(v>=n for v in maxima))
            if n>=2 and t is not None:
                cell['concentration']=concentration(obs,n,float(t[-1]-t[0])*DT_MS)
            cells[b]=cell
        comparisons[mode]=dict(duration_ms=duration,cells=cells)
    return dict(source='https://zenodo.org/records/10998457',file_sha256=RAW,graph=GRAPH,
              pretraining_counts_recovered=sum(len(r) for x in data.values() for r in x.values()),
              peaks_by_fly_and_trial=reference,comparisons=comparisons,
              matched_preparation=False,independent_units='flies within cell type')


if __name__=='__main__':
    print(json.dumps(report(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
