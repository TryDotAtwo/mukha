"""One owner per receptor, one join before the L2 and CNS phases.

The compiled inner loop calls the existing ordered population SSA and the
same strict membrane routine. Only numeric buffers and state addresses owned
by this process enter compiled code. Neither is accepted from a file.
"""
from concurrent.futures import ThreadPoolExecutor
from ctypes import cast, c_void_p
from heapq import heapify, heappop, heappush
from pathlib import Path
import math
import os

import numpy as np
from numba import njit, types
from numba.experimental import jitclass
from numba.extending import intrinsic
from numba.typed import List

from reference.grouped_vistrans import DT
from reference.packed_receptor import _advance
from reference.strict_membrane import CompiledReceptor, _integrate
from reference.absorbed_photons import G_TRP_PS
from .thermal_escape_replay import REST


def available_lanes():
    n=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    # Bound CPU workers by the container quota as well as the cpuset.
    root=Path('/sys/fs/cgroup')
    if (root/'cpu.max').is_file():
        quota,period=(root/'cpu.max').read_text().split()
        if quota!='max':
            n=min(n,(int(quota)+int(period)-1)//int(period))
    return n


# One private NumPy MT19937 per cell. Its native interface supplies exactly
# the same double draw as Generator.random(). Never share an RNG across
# threads, invoke a parallel Numba Generator method, or copy/reset a stream.
_mt=np.random.MT19937(0)
_next_double=_mt.ctypes.next_double


@intrinsic
def _owned_pointer(typingctx,addr):
    if addr!=types.uintp:
        raise TypeError('expected an owned native bit-generator address')
    def lower(ctx,builder,sig,args):
        return builder.inttoptr(args[0],ctx.get_value_type(types.voidptr))
    return types.voidptr(types.uintp),lower


@jitclass([('buf',types.int64[:,::1]),('n',types.int64),('p',types.float64[::1]),
           ('q',types.float64[::1]),('state',types.UniTuple(types.float64,7)),
           ('address',types.uintp)])
class _Owner:
    def __init__(self,buf,n,p,q,state,address):
        self.buf=buf
        self.n=n
        self.p=p
        self.q=q
        self.state=state
        self.address=address

    def random(self):
        return _next_double(_owned_pointer(self.address))


@njit(nogil=True,fastmath=False)
def _consume(owners,left,right,sites,marks,indptr,flags,g,reversal,dark,v,sizes,opened,current):
    for j in range(left,right):
        lane=owners[j]
        a,b=indptr[j],indptr[j+1]
        st=lane.state
        buf,n,p,q,op=_advance(lane.buf,lane.n,lane.p,lane.q,st[0],st[-1],lane,
                               marks[a:b],flags[a:b],sites)
        lane.buf=buf
        lane.n=n
        lane.p=p
        lane.q=q
        current[j]=G_TRP_PS*.001*max(-st[0],0.)*op
        opened[j]=op
        lane.state=_integrate(st,op,0.,True,g[j],reversal)
        sizes[j]=n
        v[j]=REST+(lane.state[0]-dark[j])


class ReceptorBatch:
    """Move packed cells into disjoint lanes until an explicit export."""
    def __init__(self,cells,dark,sites,tick):
        n=len(cells)
        if not n or len(dark)!=n:
            raise ValueError('unmatched receptor population')
        self.cells=cells
        self.tick=tick
        self.sites=sites
        self.owners=List()
        self.pending=[]
        # Keep all original bit generators strongly reachable, separately
        # from the cell handles, for the entire native call lifetime.
        self.streams=tuple(c.rng.bit_generator for c in cells)
        addresses=set()
        for j,(c,mt) in enumerate(zip(cells,self.streams,strict=True)):
            if (type(c) is not CompiledReceptor or not c.origin.valid or c.tick!=tick or
                    c.sites!=sites or type(mt) is not np.random.MT19937):
                raise ValueError('wrong packed input, clock or RNG')
            abi=mt.ctypes
            if (not abi.state_address or abi.state_address in addresses or
                    cast(abi.next_double,c_void_p).value!=cast(_next_double,c_void_p).value):
                raise ValueError('aliased stream or changed bit-generator ABI')
            addresses.add(abi.state_address)
            self.owners.append(_Owner(c.buffer,c.n,c.p,c.q,c.state,np.uintp(abi.state_address)))
            if c.origin.source is not None:
                self.pending.append((c.origin.source.next,j))
        heapify(self.pending)
        self.dark=np.asarray([d[0] for d in dark],np.float64)
        self.v=np.asarray([REST+(c.state[0]-d) for c,d in zip(cells,self.dark,strict=True)])
        self.sizes=np.asarray([c.n for c in cells],np.int64)
        self.opened=np.empty(n,np.int64)
        self.current=np.empty(n)
        self.indptr=np.empty(n+1,np.int64)
        self.indptr[0]=0
        self.clean=True
        self.published=True
        self.previous_dark=()
        self.workers=min(available_lanes(),n)
        self.pool=ThreadPoolExecutor(self.workers) if self.workers>1 else None
        self.cuts=tuple((i*n//self.workers,(i+1)*n//self.workers) for i in range(self.workers))

    def _marks(self,light):
        n=len(self.cells)
        rows={}
        counts=np.zeros(n,np.int64)
        for j,events in light.events:
            if type(j) is not int or not 0<=j<n or j in rows:
                raise ValueError('invalid receptor index')
            last=0.
            row=[]
            for offset,rank in events:
                if not (last<=offset<DT and type(rank) is int and 0<=rank<self.sites):
                    raise ValueError('invalid photon mark')
                row.append((offset,rank,-1))
                last=offset
            rows[j]=row
            counts[j]=len(row)
        lengths=counts.copy()
        start=self.tick*DT
        end=(self.tick+1)*DT
        # Only the cells with pending spontaneous proposals touch PCG64.
        # Preserve the scalar ordering at ties, including photons first.
        while self.pending and self.pending[0][0]<end:
            _,j=heappop(self.pending)
            source=self.cells[j].origin.source
            row=rows.setdefault(j,[])
            for t,rank,slot in source.before(end):
                row.append((min(math.nextafter(DT,0.),t-start),rank,slot))
            row.sort(key=lambda x:x[0])
            lengths[j]=len(row)
            heappush(self.pending,(source.next,j))
        np.cumsum(lengths,out=self.indptr[1:])
        marks=np.asarray([m for j in sorted(rows) for m in rows[j]],np.float64).reshape(-1,3)
        return counts,marks,np.empty(len(marks),bool)

    def step(self,tick,light,g,reversal,proposals):
        if not self.clean or tick!=self.tick:
            raise ValueError('incomplete or out-of-order receptor update')
        if (g.shape!=self.v.shape or g.dtype!=np.float64 or
                not np.isfinite(g).all() or (g<0).any() or not math.isfinite(reversal)):
            raise ValueError('invalid tonic conductance')
        self.clean=False
        if self.published:
            for c in self.cells:
                c.origin.valid=False
            self.published=False
        counts,marks,flags=self._marks(light)
        args=(self.sites,marks,self.indptr,flags,g,reversal,self.dark,self.v,
              self.sizes,self.opened,self.current)
        if self.pool is None:
            _consume(self.owners,0,len(self.cells),*args)
        else:
            # Disjoint writes only. Join even on error before allowing
            # recovery from a prior published checkpoint.
            futures=[self.pool.submit(_consume,self.owners,i,k,*args) for i,k in self.cuts]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                self.close()
                raise
        for j in self.previous_dark:
            self.cells[j].last_dark=()
        seen={}
        for idx in np.flatnonzero(marks[:,2]>=0):
            j=int(np.searchsorted(self.indptr,idx,side='right')-1)
            offset,rank,slot=marks[idx]
            x=(float(offset),int(rank),int(slot))
            seen.setdefault(j,[]).append((*x,bool(flags[idx])))
            proposals.append((light.tick,j,*x))
        for j,events in seen.items():
            self.cells[j].last_dark=tuple(events)
        self.previous_dark=tuple(seen)
        self.tick+=1
        self.clean=True
        return counts

    def export(self):
        if not self.clean:
            raise ValueError('cannot export an incomplete step')
        if self.published:
            return
        for c,lane in zip(self.cells,self.owners,strict=True):
            c.buffer,c.n,c.p,c.q=lane.buf,lane.n,lane.p,lane.q
            c.tick,c.state=self.tick,lane.state
            c.origin.valid=True
        self.published=True

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool=None
