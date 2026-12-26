"""Short point-path comparisons. Same phase contract and queue as Pulse."""
import numpy as np
from numba import njit

from .point_frontier import Pulse, REST, RESET, A, B, C, THRESHOLD, DELAY


@njit
def _steps(t,ptr,dst,w,gain,refr,v,g,ready,arrival,slots,count,sources,drive,read):
    # A dense update of state in row order with sparse fanout. Never combine
    # two arrivals by taking the union of the source masks.
    volts=np.empty((len(drive),len(read)),np.float64)
    currents=np.empty_like(volts)
    spikes=np.zeros((len(drive),(len(v)+7)//8),np.uint8)
    for k in range(len(drive)):
        tick=t+k
        s=tick%DELAY
        for p in range(count[s]):
            i=slots[s,p]
            if gain[i]!=0:
                for e in range(ptr[i],ptr[i+1]):
                    arrival[dst[e]]+=w[e]*gain[i]
        count[s]=0
        for j in range(len(v)):
            if ready[j]<=tick:
                v[j]=REST+A*(v[j]-REST)+C*g[j]
                if v[j]>THRESHOLD:
                    slots[s,count[s]]=j
                    count[s]+=1
                    spikes[k,j//8]|=1<<(j%8)
                g[j]=B*g[j]+arrival[j]
            arrival[j]=0.
        for i in range(len(sources)):
            j=sources[i]
            if ready[j]<=tick:
                v[j]+=drive[k,i]
        for p in range(count[s]):
            j=slots[s,p]
            v[j]=RESET
            g[j]=0.
            ready[j]=tick+refr[j]
        for i in range(len(read)):
            volts[k,i]=v[read[i]]
            currents[k,i]=g[read[i]]
    return spikes,volts,currents


class ShortPulse(Pulse):
    """Use the existing sparse implementation if storing CSC is infeasible."""

    def window(self,start,indices,drive,monitor):
        graph=self.graph
        if graph.columns is None:
            return super().window(start,indices,drive,monitor)
        if (start!=self.tick or drive.ndim!=2 or drive.shape[1]!=len(indices) or
                not np.isfinite(drive).all() or len(np.unique(indices))!=len(indices)):
            raise ValueError('window clock, input or channel conflict')
        for x in (indices,monitor):
            if (x.ndim!=1 or x.dtype.kind not in 'iu' or np.any(x<0) or np.any(x>=graph.n)):
                raise ValueError('invalid index')
        if not len(drive):
            return super().window(start,indices,drive,monitor)
        col=graph.columns
        slots=np.empty((DELAY,graph.n),np.intp)
        count=np.array([len(x) for x in self.pending],np.intp)
        for i,x in enumerate(self.pending):
            slots[i,:len(x)]=x
        bits,v,g=_steps(start,col.indptr,col.indices,col.data,self.gain,self.refractory,
                 self.v,self.g,self.ready,self.arrival,slots,count,indices,drive,monitor)
        self.pending=[slots[s,:n].copy() for s,n in enumerate(count)]
        self.tick+=len(drive)
        if not np.isfinite(self.v).all() or not np.isfinite(self.g).all():
            raise ArithmeticError('invalid final state')
        # Only unpack nonzero bytes. Timestamp major, then increasing source.
        ks,js=np.nonzero(bits)
        which,bit=np.nonzero(np.unpackbits(bits[ks,js,None],axis=1,bitorder='little'))
        events=np.column_stack((start+ks[which],8*js[which]+bit))
        return events,v,g
