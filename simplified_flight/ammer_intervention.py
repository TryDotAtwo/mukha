"""Original ArcLight time series. No model parameters are selected here."""
from pathlib import Path,PurePosixPath
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import json
import numpy as np


SOURCE='https://pmc-oa-opendata.s3.amazonaws.com/PMC10620086.1/41593_2023_1443_MOESM6_ESM.zip'
# Ammer et al. Fig. 2. Driver, control columns, blocked source files, published blocked n.
GROUPS={'VS':('R24E09',6,7,7),'LPi34':('R20D01',6,8,7),'LPi43':('R38G02',7,7,7)}
DIRECTION={'up':2,'down':6}
WINDOW=slice(38,51)
SIGN={'VS':1,'LPi34':-1,'LPi43':1}


def describe(x):
    return dict(columns=len(x),mean=float(x.mean()),sample_sd=float(x.std(ddof=1)))


def read():
    with urlopen(SOURCE,timeout=60) as res:
        blob=res.read()
    result=dict(url=SOURCE,bytes=len(blob),sha256=sha256(blob).hexdigest(),groups={},
                measure='source ArcLight -delta F/F in file units',window=[WINDOW.start,WINDOW.stop],
                angular_indices=DIRECTION,unit='data column or named source file, not inferred animal')
    print('SOURCE',len(blob),result['sha256'],flush=True)
    with ZipFile(BytesIO(blob)) as z:
        def array(k):
            a=np.load(BytesIO(z.read(k)),allow_pickle=False)
            if a.dtype.kind!='f' or not np.isfinite(a).all():raise ValueError(k)
            return a
        names=[k for k in z.namelist() if k.endswith('.npy') and not PurePosixPath(k).name.startswith('._')]
        for cell,(driver,n,m,published) in GROUPS.items():
            members=[k for k in names if driver+'-ArcLight_VT50384-TNT/' in k]
            controls=[k for k in members if k.endswith('_TNT_Ctrl_Ftrace_all.npy')]
            blocked=sorted(k for k in members if k.endswith('VT50384lexA-TNT_Ftrace_mean.npy'))
            times=[k for k in members if PurePosixPath(k).name.lower()=='time.npy']
            print('ARC_LAYOUT',driver,len(members),len(controls),len(blocked),len(times),flush=True)
            if not len(controls)==1 or len(blocked)!=m or not times:
                print('MEMBERS',members or names[:12],flush=True)
                raise ValueError(('ambiguous set',driver))
            ctrl=array(controls[0])
            off=np.stack([array(k) for k in blocked],axis=-1)
            time=array(times[0]).reshape(-1)
            if (ctrl.shape!=(75,9,n) or off.shape!=(75,9,m) or time.shape!=(75,)
                    or np.argmin(abs(time))!=WINDOW.start or np.any(np.diff(time)<=0)
                    or not all(np.array_equal(time,array(k).reshape(-1)) for k in times)):
                raise ValueError(('array axes',ctrl.shape,off.shape,time.shape,time[WINDOW]))
            row=result['groups'][cell]=dict(driver=driver,published_block_n=published,blocked_files=blocked,
                 control=controls[0],time_s=[float(time[WINDOW.start]),float(time[WINDOW.stop-1])],
                 dt_s=float(np.median(np.diff(time))))
            for direction,i in DIRECTION.items():
                x=ctrl[WINDOW,i,:].mean(axis=0)
                y=off[WINDOW,i,:].mean(axis=0)
                diff=float(y.mean()-x.mean())
                q=row[direction]=dict(control=describe(x),block=describe(y),block_minus_control=diff)
                shifts=np.array([diff])
                if published!=m:
                    if m!=published+1:raise ValueError('unresolved measurement count')
                    shifts=np.asarray([np.delete(y,k).mean()-x.mean() for k in range(m)])
                    q['leave_one_block_file_out']=[float(shifts.min()),float(shifts.max())]
                if direction=='up':q['expected_direction_under_all_inclusions']=bool(
                    SIGN[cell]*diff>0 and (SIGN[cell]*shifts>0).all())
                print('ARC',cell,direction,q,flush=True)
    return result


if __name__=='__main__':
    path=Path('vertical')
    path.mkdir(exist_ok=True)
    (path/'opponency.json').write_text(json.dumps(read(),indent=2,allow_nan=False)+'\n')
