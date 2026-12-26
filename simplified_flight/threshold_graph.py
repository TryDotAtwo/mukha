"""Maximum common activation threshold on a directed graph.

Each vertex is allowed to contribute once to a *reachability proof*.
This is not a simulator. Weight is an upper envelope for the entire
spike train, including repeated presynaptic firing, never a Boolean OR.
"""
from pathlib import Path
import os

import numpy as np
from scipy.sparse import csr_matrix


def free_bytes():
    """Bound available memory by both the worker and its cgroup."""
    limits=[]
    try:
        page=os.sysconf('SC_PAGE_SIZE')
        limits.append(os.sysconf('SC_AVPHYS_PAGES')*page)
    except (OSError,AttributeError,ValueError):
        pass
    root=Path('/sys/fs/cgroup')
    for top,used in [('memory.max','memory.current'),
                     ('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
        try:
            limits.append(int((root/top).read_text())-int((root/used).read_text()))
        except (OSError,ValueError):
            pass
    return max(0,min(limits)) if limits else None


class ThresholdGraph:
    """Input CSR has received edges in rows. Nonnegative integer capacities.

    When the outgoing index fits, scatter the actual newly eligible sources.
    In a memory-limited worker accumulate by scanning the original incoming
    rows. Both layouts preserve parallel arcs, self arcs and all contributions.
    """
    def __init__(self,indptr,indices,weights,source_units=None,*,free=None):
        p,i,w=map(np.asarray,(indptr,indices,weights))
        n=len(p)-1
        if (n<=0 or any(t.ndim!=1 or t.dtype.kind not in 'iu' for t in (p,i,w))
                or p[0]!=0 or p[-1]!=len(i) or len(i)!=len(w) or np.any(p[1:]<p[:-1])
                or (i.size and (i.min()<0 or i.max()>=n or w.min()<0))):
            raise ValueError('nonnegative incoming CSR required')
        units=np.ones(n,np.int64) if source_units is None else np.asarray(source_units)
        if (units.shape!=(n,) or units.dtype.kind not in 'iu' or units.min()<0):
            raise ValueError('one integer scale per source')
        self.n=n
        self.p,self.i,self.w=p,i,w
        max_sum=int(np.max(p[1:]-p[:-1]))*int(w.max(initial=0))*int(units.max())
        self.wide=max(max_sum,int(units.max()),int(w.max(initial=0)))>np.iinfo(np.int64).max
        self.dtype=object if self.wide else np.int64
        self.units=units.astype(self.dtype,copy=False)
        self.out=None
        self.budget=free_bytes() if free is None else free
        # Upper estimate for cast CSR, transposed CSC, working vectors,
        # column counts, frontier and the largest possible single-row scatter.
        integer=np.dtype(np.int64).itemsize
        largest_workset=(2*(len(i)+n+1)+2*len(w)+len(i)+
                         5*n+3*(n+1)+n)*integer
        self.estimate=largest_workset
        if not self.wide and self.budget is not None and self.estimate<=self.budget:
            try:
                self.out=csr_matrix((w,i,p),shape=(n,n),copy=False).tocsc()
            except MemoryError:
                self.out=None

    @property
    def layout(self):
        return 'outgoing_csc' if self.out is not None else 'incoming_rows'

    def _accumulate(self,batch,totals):
        if self.out is None:
            current=np.zeros(self.n,bool)
            current[batch]=True
            for dst in range(self.n):
                a,b=self.p[dst:dst+2]
                src=self.i[a:b]
                hit=current[src]
                if hit.any():
                    # Python integers also cover bounds wider than int64.
                    totals[dst]+=sum(int(x)*int(self.units[j]) for j,x in
                                     zip(src[hit],self.w[a:b][hit],strict=True))
        else:
            edge=self.out
            for src in batch:
                a,b=edge.indptr[src:src+2]
                np.add.at(totals,edge.indices[a:b],
                          edge.data[a:b].astype(np.int64,copy=False)*self.units[src])

    def critical(self,seeds,ceiling):
        """Maximum feasible integer threshold, clipped above at ceiling.

        Zero denotes no positive-capacity path from any source.
        """
        def subset(items):
            x=np.asarray(tuple(items))
            if x.size and (x.ndim!=1 or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=self.n):
                raise ValueError('invalid vertex set')
            return np.unique(x.astype(np.intp))
        if type(ceiling) is not int or ceiling<=0:
            raise ValueError('positive integral threshold required')
        wave=subset(seeds)
        empty=not wave.size
        scores=np.full(self.n,-1,dtype=object if ceiling>np.iinfo(np.int64).max else np.int64)
        totals=np.zeros(self.n,dtype=self.dtype)
        scores[wave]=ceiling
        level=ceiling
        history=[]
        while wave.size:
            self._accumulate(wave,totals)
            open_set=scores<0
            if not open_set.any():
                break
            strongest=int(totals[open_set].max())
            if strongest<level:
                history.append((level,int((~open_set).sum()),strongest))
                level=strongest
            if level==0:
                scores[open_set]=0
                break
            wave=np.flatnonzero(open_set & (totals>=level))
            scores[wave]=level
        if empty:
            scores.fill(0)
        return scores,history
