"""Complementary start phases test a consequence of linearity on actual T5 somatic data."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
from urllib.request import urlopen
from collections import Counter
import re
import json
import numpy as np
from scipy.io import loadmat

REPO='reiserlab/T5ConductanceModel'
REV='fe52053dda84d49a124e6c1f141dd461eba9630c'
SOURCE=f'https://codeload.github.com/{REPO}/zip/{REV}'
# optimize_model.m, vm_bars_and_gratings and run_vm_mg
ONSET=25.
MG=1
PHASES=8
CYCLES=3


def windows(p,d):
    protocol=np.atleast_1d(p.protocol).astype(int)
    times=np.asarray(p.t,dtype=object).ravel()
    if len(protocol)!=len(times):raise ValueError('metadata/time count')
    target=np.flatnonzero(protocol==MG)
    if not len(target):return []
    phases=np.asarray(p.phase_mg,int)
    dur=np.asarray(p.stimdur_mg).ravel()
    positions=[set(map(int,np.atleast_1d(z))) for z in p.PosD_mg]
    coordinates=sorted(set.union(*positions))
    if np.any(np.diff(coordinates)!=1):raise ValueError(('spatial axis',coordinates))
    raw=np.asarray(d.vm_all_mg,float).ravel()
    if len(positions)!=PHASES or len(target)!=len(phases) or len(dur)!=len(target):
        raise ValueError('ambiguous grating axes')
    result=[]
    lo=0
    for j,k in enumerate(target):
        t=np.asarray(times[k],float).ravel()
        y=raw[lo:lo+len(t)]
        lo+=len(t)
        if (len(y)!=len(t) or not np.isfinite(y).all() or not np.isfinite(t).all() or
                np.any(np.diff(t)<=0) or not np.any(t<ONSET)):
            raise ValueError('invalid recording samples')
        mask=np.array([[x in positions[number-1] for x in coordinates] for number in phases[j]],bool)
        signs=[q for q in (1,-1) if np.array_equal(np.roll(mask,-1,axis=0)[:,1:-1],
                                                   np.roll(mask,q,axis=1)[:,1:-1])]
        if len(signs)!=1:raise ValueError(('phase order',phases[j],mask.astype(int)))
        result.append((float(dur[j]),signs[0],t,mask,y))
    if lo!=len(raw):raise ValueError(('unassigned samples',lo,len(raw)))
    return result


def integrate(rows,onset):
    step=rows[0][0]
    count=rows[0][3].shape[1]
    if not all(dur==step and mask.shape==(PHASES,count) for dur,_,time,mask,_ in rows):
        raise ValueError('unmatched spatial supports')
    # Work in the deposited ms clock. The model's 25 ms lag is not a
    # physical pre-stimulus interval. Use only the common time before 0.
    left=max(time[0] for _,_,time,_,_ in rows)
    right=min(time[-1] for _,_,time,_,_ in rows)
    period=PHASES*step
    if left>=0:raise ValueError('no prestimulus support')
    ends=onset+np.arange(CYCLES+1)*period
    t=np.unique(np.concatenate([np.array([left,0.,right]),ends]+[v[2] for v in rows]))
    t=t[(t>=left)&(t<=right)]
    pair=[]
    for sign in (1,-1):
        same=[(mask,np.interp(t,time,y)) for _,s,time,mask,y in rows if s==sign]
        if len(same)!=2 or not np.array_equal(same[0][0],~same[1][0]):
            raise ValueError('two complements required per direction')
        pair.append((same[0][1]+same[1][1])/2)
    a,b=pair
    def moments(x,lo,hi):
        # Exact first and second time moments of the piecewise-linear traces.
        sel=(t>=lo)&(t<=hi)
        s=t[sel]
        if s[0]!=lo or s[-1]!=hi:raise ValueError('incomplete time support')
        q=x[sel]
        start,end=q[:-1],q[1:]
        weights=np.diff(s)/(hi-lo)
        return (float(weights@((start+end)/2)),
                float(np.sqrt(weights@((start**2+start*end+end**2)/3))))
    a0=moments(a,left,0.)[0]
    b0=moments(b,left,0.)[0]
    a,b=a-a0,b-b0
    g=a-b
    blank=moments(g,left,0.)[1]
    metrics=[]
    for lo,hi in zip(ends[:-1],ends[1:],strict=True):
        if hi>right:break
        mean,rms=moments(g,lo,hi)
        metrics.append(dict(lo_ms=float(lo),hi_ms=float(hi),mean=mean,rms=rms,
                           plus=moments(a,lo,hi)[0],minus=moments(b,lo,hi)[0]))
    return dict(step_ms=step,positions=count,origin_ms=onset,period_ms=period,
                common_support_ms=[float(left),float(right)],
                dt_ms=[float(np.median(np.diff(q[2]))) for q in rows],
                blank_gap=a0-b0,blank_rms=blank,cycles=metrics)




def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    result=dict(source=SOURCE,revision=REV,measurement='Somatic voltage in deposited d.vm_all_mg units',
          sign='increasing minus decreasing author position index',independent_animals_unknown=True,
          experiment='paired phase identity',recordings={},groups={},unavailable={})
    with urlopen(SOURCE,timeout=90) as src:
        blob=src.read()
    with ZipFile(BytesIO(blob)) as archive:
        files={int(m.group(1)):path for path in archive.namelist()
               if (m:=re.search(r'/data_cell_(\d+)_all\.mat$',path))}
        print('SOURCE',len(blob),sorted(files),flush=True)
        for num,name in sorted(files.items()):
            raw=archive.read(name)
            source=loadmat(BytesIO(raw),squeeze_me=True,struct_as_record=False,variable_names=['p','d'])
            p,d=source['p'],source['d']
            counts=Counter(map(int,np.atleast_1d(p.protocol)))
            if not counts[MG]:
                result['unavailable'][num]='no moving grating protocol'
                continue
            key=np.flatnonzero(p.protocol==MG)[0]
            t=np.atleast_1d(p.t[key])
            if not result['recordings']:
                print('LAYOUT',num,p._fieldnames,d._fieldnames,counts,flush=True)
                print('GRATINGS',np.shape(d.vm_all_mg),np.shape(p.t),np.shape(p.phase_mg),
                      np.asarray(p.stimdur_mg).tolist(),np.asarray(p.phase_mg).tolist(),flush=True)
                print('POSITIONS',[np.atleast_1d(u).tolist() for u in p.PosD_mg],
                      'TIME',t[0],t[-1],len(t),np.median(np.diff(t)),flush=True)
                print('RANGES',*[np.asarray(getattr(obj,k)).ravel().tolist() for obj,k in [
                     (p,'tmin_mg'),(p,'tmax_mg'),(p,'tmin0_mg'),(p,'tmax0_mg'),
                     (d,'ind_ref1_mg'),(d,'ind_ref2_mg')]],flush=True)
            rows=windows(p,d)
            tests=[integrate([v for v in rows if v[0]==step],origin)
                   for step in sorted(set(v[0] for v in rows)) for origin in (ONSET,0.)]
            result['recordings'][num]=dict(source=Path(name).name,sha256=sha256(raw).hexdigest(),tests=tests)
            for x in tests:
                result['groups'].setdefault((x['positions'],x['step_ms'],x['origin_ms'],len(x['cycles'])),[]).append(x)
    groups={}
    for (width,step,origin,ncycles),r in result['groups'].items():
        cycle=np.array([[y['mean'] for y in q['cycles']] for q in r])
        rms=np.array([[y['rms'] for y in q['cycles']] for q in r])
        baseline=np.array([q['blank_rms'] for q in r])
        stats=dict(records=len(r),mean_by_cycle=cycle.mean(axis=0).tolist(),
                positive_by_cycle=(cycle>0).sum(axis=0).tolist(),
                rms_median_by_cycle=np.median(rms,axis=0).tolist(),pre_rms_median=float(np.median(baseline)),
                greater_than_blank=(rms>baseline[:,None]).sum(axis=0).tolist(),
                pre_offset_mean=float(np.mean([q['blank_gap'] for q in r])))
        groups[f'{width}pos-{step:g}ms-{origin:g}lag-{ncycles}cycles']=stats
        print('COMPLEMENT',width,step,origin,ncycles,json.dumps(stats),flush=True)
    if not groups:raise ValueError('no usable complementary phases')
    result['groups']=groups
    (out/'complement.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
