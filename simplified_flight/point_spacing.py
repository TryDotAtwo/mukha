"""Earliest re-firing and first-spike closure for point LIF networks.

Every graph operation is on upper bounds, never a simulated brain tick.
The integer grid is rounded outward, including the unused impulse tail.
"""
from decimal import Decimal, ROUND_CEILING, localcontext
import math

import numpy as np
from scipy.sparse import csr_matrix

from .thermal_recruitment_boundary import A, B, C, GAP, REFRACTORY, UNIT
from .threshold_graph import free_bytes


def grid(max_contacts, max_kick):
    """Positive response tables for the real recurrence with the pinned constants.

    Enclose both decimal physical constants and the stored binary coefficients.
    Count a discarded tail as if the source could fire on every tick.
    """
    with localcontext() as ctx:
        ctx.rounding=ROUND_CEILING
        d=Decimal
        def upper(value):
            return int(value.to_integral_value(rounding=ROUND_CEILING))
        a=max(d(A),d('-.005').exp().next_plus())
        b=max(d(B),d('-.02').exp().next_plus())
        c=max(d(C),(a-d('-.02').exp().next_minus())/3)
        u=max(d(UNIT),d('.02'))
        dc=c*u
        da=1-a
        db=1-b
        # Compute lower denominators for the positive geometric bounds.
        da=da.next_minus()
        db=db.next_minus()
        peak=dc/da/db
        ext=a/da*d(float(max_kick))
        room=int(np.iinfo(np.int64).max)
        scale=room//(max(1,upper(peak))*max_contacts+upper(ext)+upper(d(GAP))+1)
        if scale<1:
            raise OverflowError('row needs wider than int64')
        samples=[]
        response=d(0)
        source=dc
        while True:
            response=a*response+source
            source=b*source
            samples.append(upper(response*scale))
            remain=(a*response+source/db)/da
            if remain*scale<=1:
                break
        # Check actual integer ranges including upward rounding at every age.
        if max_contacts*(sum(samples)+1)+upper(ext*scale)>room:
            raise OverflowError('rounded row needs wider than int64')
        return scale, np.array(samples,dtype=np.int64), a, da


def _recompute_rows(ptr,source,weight,eligible,unrestricted,direct,levels,tables,limit,intervals,refractory):
    # Execute the same integer comparisons as PointClosure.earliest on
    # recurrent rows. One accumulator per row, every parallel edge counted.
    horizon=tables.shape[0]
    result=intervals.copy()
    for i in eligible:
        if unrestricted[i]:
            result[i]=1
            continue
        if direct[i]:
            continue
        lo=0
        hi=intervals[i]-refractory if intervals[i] else horizon+1
        while hi>lo+1:
            mid=(lo+hi)//2
            bound=0
            for edge in range(ptr[i],ptr[i+1]):
                value=tables[mid-1,levels[source[edge]]]
                bound+=weight[edge]*value
                if bound>limit:
                    break
            if bound>limit:
                hi=mid
            else:
                lo=mid
        result[i]=hi+refractory
    return result


try:
    from numba import njit
    _batch=njit(_recompute_rows)
except ImportError:
    _batch=None


class PointClosure:
    """No dependence on endpoint identities. Input is a weighted incoming CSR."""

    def __init__(self,ptr,src,weight,drive,unrestricted=()):
        n=len(ptr)-1
        if (weight.dtype.kind not in 'ui' or weight.min(initial=0)<0 or
                len(src)!=len(weight) or ptr[0]!=0 or ptr[-1]!=len(src) or
                np.any(ptr[1:]<ptr[:-1]) or (len(src) and (src.min()<0 or src.max()>=n))):
            raise ValueError('nonnegative integer contacts required')
        if (drive.shape!=(n,) or not np.isfinite(drive).all() or np.any(drive<0)):
            raise ValueError('expected finite nonnegative finish increments')
        if not np.can_cast(weight.dtype,np.int64,casting='safe'):
            if int(weight.max(initial=0))>np.iinfo(np.int64).max:
                raise OverflowError('contact count out of range')
            weight=weight.astype(np.int64)
        self.csr=csr_matrix((weight,src,ptr),shape=(n,n),copy=False)
        max_contacts=int((self.csr@np.ones(n,dtype=np.int64)).max())
        self.scale,self.h,a,da=grid(max_contacts,float(drive.max()))
        self.limit=int(GAP)*self.scale
        if GAP!=int(GAP):
            raise ValueError('pinned threshold is not integral')
        self.unrestricted=set(unrestricted)
        self.drive=np.zeros(n,np.int64)
        self.injections={}
        with localcontext() as ctx:
            ctx.rounding=ROUND_CEILING
            for i in np.flatnonzero(drive):
                q=Decimal(float(drive[i]))*self.scale*a/da
                self.drive[i]=int(q.to_integral_value(rounding=ROUND_CEILING))
                self.injections[int(i)]=(q,a)
        self.tables={}
        self.peaks={0:0}
        self.free=free_bytes()
        self.cache_size=0

    def table(self,r):
        """Bound trains of spacing r at every possible age since reset."""
        if r in self.tables:
            return self.tables[r]
        # Each column sums a packed train on one residue class.
        h=self.h
        width=min(r,len(h))
        tail=(-len(h))%width
        z=np.pad(h,(0,tail)).reshape(-1,width)
        np.cumsum(z,axis=0,out=z)
        v=z.ravel()[:len(h)]
        np.maximum.accumulate(v,out=v)
        self.peaks[r]=int(v[-1])+1
        if self.free is not None and self.cache_size+z.nbytes<=self.free:
            self.tables[r]=v
            self.cache_size+=z.nbytes
        return v

    def earliest(self,i,periods):
        if i in self.unrestricted:
            return 1
        lo,hi=self.csr.indptr[i:i+2]
        counts={}
        for j,w in zip(self.csr.indices[lo:hi],self.csr.data[lo:hi],strict=True):
            r=int(periods[j])
            if r:
                counts[r]=counts.get(r,0)+int(w)
        # Binary search monotone prefix bounds. If crossing requires a
        # longer train, return the proved lower bound at this horizon.
        lo,hi=0,len(self.h)+1
        while hi>lo+1:
            k=(hi+lo)//2
            total=sum(w*int(self.table(r)[k-1]) for r,w in counts.items())
            if i in self.injections:
                q,a=self.injections[i]
                with localcontext() as ctx:
                    ctx.rounding=ROUND_CEILING
                    # exp bound a is an upper envelope for each summand.
                    power=(a**k).next_minus()
                    total+=int((q*(1-power)).to_integral_value(rounding=ROUND_CEILING))
            if total>self.limit:
                hi=k
            else:
                lo=k
        return REFRACTORY+hi

    def solve(self,forced):
        n=len(self.drive)
        # 0 denotes proven silence so far. Allow earlier spikes first,
        # including those on recurrent and self edges.
        external=np.zeros(n,bool)
        external[list(forced)]=True
        period=np.zeros(n,dtype=np.int64)
        for i in forced:
            period[i]=1 if i in self.unrestricted else REFRACTORY
        history=[]
        special=np.zeros(n,bool)
        special[list(self.unrestricted)]=True
        has_drive=self.drive>0
        while True:
            values,inverse=np.unique(period,return_inverse=True)
            for r in values:
                if int(r) not in self.peaks:
                    self.table(int(r))
            cap=np.array([self.peaks[int(r)] for r in values],dtype=np.int64)
            upper=self.csr@cap[inverse]+self.drive
            eligible=np.flatnonzero((upper>self.limit)&~external)
            # One column per *present* spacing, using the same rounded
            # prefix tables as the scalar external-drive calculation.
            space=len(self.h)*len(values)*self.h.itemsize
            free=free_bytes()
            if _batch is not None and free is not None and space<=free:
                tables=np.zeros((len(self.h),len(values)),np.int64)
                for column,r in enumerate(values):
                    if r:
                        tables[:,column]=self.table(int(r))
                nxt=_batch(self.csr.indptr,self.csr.indices,self.csr.data,
                           eligible,special,has_drive,inverse,tables,self.limit,period,REFRACTORY)
                del tables
                scalar=eligible[has_drive[eligible]]
            else:
                nxt=period.copy()
                scalar=eligible
            for i in scalar:
                nxt[i]=self.earliest(int(i),period)
            if np.any((period>0)&((nxt==0)|(nxt>period))):
                raise ArithmeticError('lost previously admitted spike train')
            changed=int(np.count_nonzero(nxt!=period))
            if not changed:
                print('CLOSED',len(history)+1,len(eligible),len(values),flush=True)
            history.append([int((period>0).sum()),changed])
            if not changed:
                return period,upper,history
            period=nxt
