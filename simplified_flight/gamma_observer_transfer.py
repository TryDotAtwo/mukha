"""Out-of-protocol test of the gamma1 observation, without a fitted time shift."""
import json
from pathlib import Path
import sys
from hashlib import file_digest
from zipfile import ZipFile

from .gamma_cohort import (ASSIGNMENT,FILES,checked,load_workbook,loadmat,
                           BytesIO,DURATION_S,np)
from .teacher_spike_windows import max_count

ARCHIVE='b9f4a50f45041c7165b4bcd416673750ef55cd664edc0df96ed4d6a60a927409'
SHEETS={'PPL101':(13,'Panel d–h','2015d50a215c02e84d1336711cb3a1f17e0da6a8c9db133d81f06252d9da1be5'),
        'MBON11':(14,'Panel g','f6a80e3eff80a2731c7b45c7c36bb200bc42127440eaf1390ec9a39454e31862')}
ODORS={'3% BEN':'BEN_H','1% OCT':'OCT','0.3% BEN':'BEN_L','1% EtA':'EtA','ACV':'VIN'}


def table(root,role):
    num,sheet,sha=SHEETS[role]
    w=load_workbook(checked(root,num,sha),read_only=True,data_only=True)
    rows=list(w[sheet].values)
    w.close()
    if (FILES[role][2] not in rows[0][0] or
        [r.strip() for r in rows[1][1:6]]!=list(ODORS)):
        raise ValueError('odor coding')
    result={}
    for j,row in enumerate(rows[2:],1):
        if row[0]=='AVG':
            break
        if row[0]!=f'Fly#-{j}':
            raise ValueError('unidentified animal')
        result[f'Fly{j:02d}']=dict(zip(ODORS.values(),row[1:6],strict=True))
    if not result or not np.isfinite([list(x.values()) for x in result.values()]).all():
        raise ValueError('incomplete response')
    return result


def read(z,path,seconds):
    m=loadmat(BytesIO(z.read(path)),variable_names=['t','imagingRate','DetectedSpikes'],
              simplify_cells=True)
    p=np.atleast_1d(m['DetectedSpikes'])
    n=seconds*1000
    if (m['imagingRate']!=1000 or not np.array_equal(np.rint(m['t']*1000),np.arange(n))
            or np.any(p!=np.rint(p)) or np.any(np.diff(p)<=0) or np.any((p<1)|(p>n))):
        raise ValueError(('clock or events',path))
    return p.astype(np.int64)-1


def response(peaks,pre):
    hz=1000
    start=int(hz*DURATION_S)
    n0,n1,n2=np.searchsorted(peaks,[start-hz*pre,start,start*2])
    return (n2-n1)/DURATION_S-(n1-n0)/pre


def audit(samples,prior):
    out={}
    for d in {int(r['duration_ms']) for r in prior}:
        for width in (d,d+1):
            counts={fly:max(max_count(t,width) for t in seqs.values()) for fly,seqs in samples.items()}
            out[width]=dict(max_by_fly=counts,max_count=max(counts.values()),
                reached_by_recorded_flies={n:sum(v>=n for v in counts.values())
                     for n in sorted({r['spikes'] for r in prior if r['duration_ms']==d})})
    return out


def main(root):
    src=root/'Figure2.zip'
    with src.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!=ARCHIVE:
            raise ValueError('different untrained archive')
    ref=json.loads(Path('reports/teacher_spike_windows.json').read_text())
    output=dict(archive=ARCHIVE,panels={},assay_matches_cockpit=False,fit=False)
    with ZipFile(src) as z:
        for role,(num,sheet,sha) in SHEETS.items():
            _,name,line,_=ASSIGNMENT[role]
            expected=table(root,role)
            prior=[dict(duration_ms=r['duration_ms'],spikes=v['spikes']) for k,r in ref['comparisons'].items()
                   if k.startswith('ambient_') for v in r['cells'].values() if v['role']==role]
            samples={}
            for fly,stims in expected.items():
                samples[fly]={o:read(z,f'Figure2/Panel c/{name}/{name}_{line},pAce_{fly}_{o}.mat',
                                     3*DURATION_S) for o in stims}
            panel=output['panels'][role]=dict(sheet=sheet,workbook=sha,
                  matched=len(samples)*len(ODORS),odor_all_times=audit(samples,prior),test={})
            for pre in (3,5):
                diff=[]
                fails=[]
                for fly,a in samples.items():
                    for odor,t in a.items():
                        x=float(response(t,pre))
                        y=expected[fly][odor]
                        diff.append(abs(x-y))
                        if round(x*15)!=round(y*15):
                            fails.append([fly,odor,x,y])
                panel['test'][pre]=dict(max_abs_error_Hz=max(diff),mae_Hz=sum(diff)/len(diff),
                    disagreements=len(fails),first=fails[0] if fails else None,
                    all_agree=not fails)
            if role=='PPL101':
                shock={f:{'shock':read(z,f'Figure2/Panel ad/{name}/{name}_{f}_{line},pAce_3xshock.mat',
                                            10)} for f in expected}
                panel['shock_all_times']=audit(shock,prior)
    return output


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
