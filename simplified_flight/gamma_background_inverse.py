"""Which contiguous pre-odour count windows could generate all of Huang Fig. 3?

Secondary source reconstruction. The nominal five-second analysis remains
separate. No choice between windows by magnitude of a biological effect.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .gamma_cohort import (ASSIGNMENT, FILES, STAGES, DURATION_S, SOURCE, RAW,
                           block, checked, summary, peaks_ms)

HZ=1000
T=int(HZ*DURATION_S)


def runs(x):
    v=np.flatnonzero(x)
    if not v.size:
        return []
    return [[int(g[0]),int(g[-1])] for g in np.split(v,np.where(np.diff(v)>1)[0]+1)]


def compatible(t,length,count):
    """All integer starts. j peaks earlier, j+count earlier than the end."""
    keep=np.zeros(T-length+1,dtype=bool)
    if count<0 or count>len(t):
        return keep
    # Keep peaks in [start,start+length). Sentinels cap the preperiod.
    a=np.r_[-1,t,T]
    j=np.arange(len(t)+1-count)
    lo=np.maximum.reduce([np.zeros_like(j),a[j]+1,a[j+count]+1-length])
    hi=np.minimum.reduce([np.full_like(j,T-length),a[j+1],a[j+count+1]-length])
    for l,h in zip(lo,hi):
        if l<=h:
            keep[l:h+1]=True
    return keep


def summary_panel(v,bg,scale):
    def hz(arr):
        return summary(arr/scale)
    def bias(x):
        d=x[:,0]-x[:,1]
        return d-d[:,:1]
    b=bias(v)
    by_stage={}
    for i,t in enumerate(STAGES):
        by_stage[t]=dict(bias=hz(b[:,i]),background_bias=hz(bias(bg)[:,i]),
            plus_change=hz(v[:,0,i]-v[:,0,0]),minus_change=hz(v[:,1,i]-v[:,1,0]))
    return dict(observed_Hz=by_stage,paired_recovery_Hz=hz(b[:,-1]-b[:,-2]))


def reconstruct(root):
    # Any count in L frames at 1 kHz has reduced denominator <= T.
    # Distinct possible fractions are separated by at least 1/T**2.
    # Refuse a non-unique interpretation at the export resolution.
    records=[]
    result=dict(archive=RAW,workbook=SOURCE,units='Hz',hz=HZ,secondary=True,
                duration_frames=T,panels={},identified_author_algorithm=False)
    denominator=1
    with ZipFile(checked(root,0,RAW)) as z:
        for role,(panel,cell,line,_) in ASSIGNMENT.items():
            ref,hdr=block(checked(root,8,SOURCE),'Panel '+panel,FILES[role][2],
                          ['CS+','CS-','bias'])
            data=result['panels'][role]=dict(line=line,ids=sorted(ref),header=hdr)
            a=np.stack([ref[f] for f in data['ids']])
            delta=a[:,0]-a[:,1]
            data['max_workbook_bias_identity_error_Hz']=float(abs(delta-delta[:,:1]-a[:,2]).max())
            rows=[]
            for (i,j,k),r in np.ndenumerate(a[:,:2]):
                fly=data['ids'][i]
                peaks=peaks_ms(z,panel,cell,line,fly,STAGES[k],'+-'[j])
                before=peaks[peaks<T]
                on=int(np.sum((peaks>=T)&(peaks<2*T)))
                raw=on/DURATION_S-r
                expected=Fraction(float(raw)).limit_denominator(T)
                if abs(float(expected)-raw)>=1/(2*T*T):
                    raise ValueError('no uniquely resolved count background')
                denominator=math.lcm(denominator,(expected/HZ).denominator)
                row=(before,on,expected)
                records.append(row)
                rows.append(row)
            data['n_presentations']=len(rows)
            data['max_equation_residual_Hz']=float(max(abs(on/DURATION_S-float(b)-r)
                for (_,on,b),r in zip(rows,a[:,:2].ravel())))
            inferred=np.asarray([float(b) for _,_,b in rows]).reshape(a[:,:2].shape)
            # Exact integer contrasts, so true ties remain ties.
            scale=math.lcm(*(b.denominator for _,_,b in rows),int(DURATION_S))
            rates=np.rint(a[:,:2]*scale).astype(np.int64)
            backgrounds=np.rint(inferred*scale).astype(np.int64)
            data.update(summary_panel(rates,backgrounds,scale))
            data['role_order']=['+','-']
            data['stage_order']=STAGES
            data['individual_bias_Hz']=(((rates[:,0]-rates[:,1])-
                (rates[:,0]-rates[:,1])[:,:1])/scale).tolist()
    result['minimum_common_frames']=denominator
    result['possible']={}
    for length in range(denominator,T+1,denominator):
        ok=np.ones(T-length+1,dtype=bool)
        for t,_,b in records:
            count=b*length/HZ
            if count.denominator!=1:
                raise ArithmeticError('invalid common count grid')
            ok&=compatible(t,length,count.numerator)
        result['possible'][length]=dict(start_intervals_inclusive_ms=runs(ok),
                total=int(ok.sum()))
    # The immediately preceding three seconds were fixed in the secondary plan.
    length=3*HZ
    errors=[float(on/DURATION_S-(len(t)-np.searchsorted(t,T-length))*HZ/length
                      -(on/DURATION_S-float(b))) for t,on,b in records]
    result['immediate_three_seconds']=dict(max_abs_resolved_error_Hz=max(map(abs,errors)),
        disagreements=sum(int(Fraction(int(np.sum(t>=T-length))*HZ,length)!=b)
                          for t,_,b in records))
    return result


if __name__=='__main__':
    print(json.dumps(reconstruct(Path(sys.argv[1])),indent=2,allow_nan=False))
