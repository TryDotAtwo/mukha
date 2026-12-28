"""Same-cell departures from superposition of exactly matched static frames."""
import json
import re
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from .t5_complement import windows, REV, SOURCE, MG, PHASES

SG=2


def static(p,d):
    target=np.flatnonzero(np.atleast_1d(p.protocol)==SG)
    raw=np.asarray(d.vm_all_sg,float).ravel()
    table={}
    start=0
    for k,time_index in enumerate(target):
        step=float(p.stimdur_sg[k])
        mask=frozenset(map(int,np.atleast_1d(p.posD_sg[k])))
        t=np.asarray(p.t[time_index],float).ravel()
        stop=start+len(t)
        y=raw[start:stop]
        if ((step,mask) in table or not (t[0]<0<t[-1]) or np.any(np.diff(t)<=0)
             or not np.isfinite(t).all() or not np.isfinite(y).all() or len(y)!=len(t)):
            raise ValueError(('bad or nonunique static record',step,k))
        if start+1!=d.ind_ref1_sg[k] or stop!=d.ind_ref2_sg[k]:
            raise ValueError(('static time/voltage offset',k,start,stop))
        table[(step,mask)]=(k+1,t,y)
        start=stop
    if start!=len(raw) or len(table)!=len(p.posD_sg) or len(table)!=len(p.stimdur_sg):
        raise ValueError('unassigned static samples')
    return table


def mean(t,y,lo,hi):
    if t[0]>lo or t[-1]<hi or hi<=lo:raise ValueError('outside recording')
    grid=np.r_[lo,t[(t>lo)&(t<hi)],hi]
    return float(np.trapezoid(np.interp(grid,t,y),grid)/(hi-lo))


def prefix(rows,table,coords):
    step=rows[0][1][0]
    protocols=[]
    for i,(_,s,t,mask,y) in rows:
        frames=[table[step,frozenset(coords[q].tolist())] for q in mask]
        protocols.append((i,s,t,y,frames))
    starts=[{x[4][0][0] for x in protocols if x[1]==s} for s in (1,-1)]
    if len(protocols)!=4 or len(starts[0])!=2 or starts[0]!=starts[1]:
        raise ValueError('starting frames are not paired by direction')
    if any(not np.array_equal(v[3],~w[3]) for i,(_,v) in enumerate(rows)
           for _,w in rows[i+1:] if v[1]==w[1]):
        raise ValueError('missing complementary phases')
    left=max(max(t[0] for _,_,t,_,_ in protocols),
             max(t[0] for *_,frames in protocols for _,t,_ in frames))
    max_steps=min(PHASES,int(min(min(t[-1] for _,_,t,_,_ in protocols),
                            min(t[-1] for *_,frames in protocols for _,t,_ in frames))//step))
    if max_steps<2 or left>=0:raise ValueError('lack of usable time support')
    records=[]
    for i,s,t,y,frames in protocols:
        baseline=mean(t,y,left,0.)
        pieces=np.zeros((max_steps,max_steps))
        actual=[]
        for j in range(max_steps):
            actual.append(mean(t,y,step*j,step*(j+1))-baseline)
            for k,(_,t0,y0) in enumerate(frames[:j+1]):
                lag=j-k
                pieces[j,k]=mean(t0,y0,lag*step,(lag+1)*step)-mean(t0,y0,left,0.)
        records.append(dict(mg=i,direction='pd' if s==1 else 'nd',sg=[f[0] for f in frames],
                     actual=actual,prediction=pieces.sum(axis=1).tolist()))
    result=dict(step_ms=step,width=len(coords),baseline_start_ms=float(left),
                steps=max_steps,matched=records)
    for sign in ('pd','nd'):
        pairs=[x for x in records if x['direction']==sign]
        a,b=(np.mean([r[name] for r in pairs],axis=0) for name in ('actual','prediction'))
        result[sign]=dict(measured=a.tolist(),predicted=b.tolist(),residual=(a-b).tolist())
    result['gap']={k:(np.array(result['pd'][k])-result['nd'][k]).tolist() for k in result['pd']}
    return result


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    result=dict(source=SOURCE,revision=REV,measurement='somatic voltage in deposited units',
        indexing='within protocol, one-based',primary='second physical frame, no latency shift',
        independent_animals_unknown=True,recordings={},unmatched={},groups={})
    with urlopen(SOURCE,timeout=90) as src:
        blob=src.read()
    groups={}
    with ZipFile(BytesIO(blob)) as archive:
        for name in sorted(archive.namelist()):
            m=re.search(r'/data_cell_(\d+)_all\.mat$',name)
            if not m:continue
            num=int(m.group(1))
            mat=loadmat(BytesIO(archive.read(name)),squeeze_me=True,struct_as_record=False,variable_names=['p','d'])
            p,d=mat['p'],mat['d']
            if MG not in np.atleast_1d(p.protocol):
                result['unmatched'][num]='no moving grating'
                continue
            coords=np.unique(np.concatenate([np.atleast_1d(z) for z in p.PosD_mg])).astype(int)
            table=static(p,d)
            rows=windows(p,d)
            matched=result['recordings'][num]=[]
            for step in sorted({r[0] for r in rows}):
                if not any(v[0]==step for v in table):
                    result['unmatched'].setdefault(num,[]).append(step)
                    continue
                r=prefix([(i,v) for i,v in enumerate(rows,1) if v[0]==step],table,coords)
                matched.append(r)
                groups.setdefault((len(coords),step),[]).append(r)
    for (width,step),g in sorted(groups.items()):
        n=min(a['steps'] for a in g)
        v=result['groups'][f'{width}pos-{step:g}ms']=dict(records=len(g),shared_frames=n)
        for s in ('pd','nd','gap'):
            r=v[s]={}
            for k in ('measured','predicted','residual'):
                x=np.array([a[s][k][:n] for a in g])
                r[k]=x.mean(axis=0).tolist()
                if k=='residual':
                    r['positive']=(x>0).sum(axis=0).tolist()
                    r['median_abs']=np.median(abs(x),axis=0).tolist()
                    r['after_first_per_record_mean']=float(x[:,1:].mean())
                    r['second_exceeds_first_abs']=int((abs(x[:,1])>abs(x[:,0])).sum())
            print('PAIR',width,step,len(g),n,s,json.dumps(r),flush=True)
    if not groups:raise ValueError('no grating pairs')
    (out/'static-pairs.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
