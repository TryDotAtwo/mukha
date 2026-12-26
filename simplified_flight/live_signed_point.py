"""Short induction-off full-anatomy experiments, physical inputs only.

All state here belongs to one episode. No event substitutions, learned
weights, imposed interneuron drives, flight commands or access to telemetry.
"""
from types import SimpleNamespace

import numpy as np
from numba import njit

from .active_visual_transfer import layouts
from .active_vs_transfer import extended
from .lamina_ort import LaminaOrt
from .point_frontier import Routes
from .retinal_vertical import PARAMETERS
from .thermal_access import NONREFRACTORY_ID, NONREFRACTORY_ROW
from .thermal_escape_replay import A,B,C,REST,RESET,REFRACTORY,THRESHOLD,DT_MS,DELAY


@njit
def _prepare(t,outgoing,ptr,other,w,unit,queued,count,activity,v,g,ready,inbox,stimulus):
    s=t%DELAY
    if count[s]:
        if outgoing:
            for k in range(count[s]):
                i=queued[s,k]
                if unit[i]:
                    for e in range(ptr[i],ptr[i+1]):
                        inbox[other[e]]+=w[e]*unit[i]
        else:
            # Incoming CSR needs no full transpose. Retain canonical order.
            for k in range(count[s]):
                activity[queued[s,k]]=True
            for i in range(len(v)):
                for e in range(ptr[i],ptr[i+1]):
                    j=other[e]
                    if activity[j]:
                        inbox[i]+=w[e]*unit[j]
            for k in range(count[s]):
                activity[queued[s,k]]=False
    count[s]=0
    for j in range(len(v)):
        if not np.isfinite(stimulus[j]):
            raise ValueError('nonfinite physical drive')
        if t>=ready[j]:
            v[j]=REST+A*(v[j]-REST)+C*g[j]
            if v[j]>THRESHOLD:
                queued[s,count[s]]=j
                count[s]+=1
            g[j]=B*g[j]+inbox[j]
            v[j]+=stimulus[j]
        inbox[j]=0.


class Topology:
    """Bind once. Every replaced pair has one graded owner."""
    def __init__(self,a,paths,vision,labels):
        if a.ids[NONREFRACTORY_ROW]!=NONREFRACTORY_ID:
            raise ValueError('unmatched refractory exception')
        vs,lpi,dn,extension,rates,vpn=extended(a,paths,labels)
        ids,_,_,operators,_,excluded=layouts(a,paths,vision.body_ids,extend=extension)
        rows=np.array([a.lookup[b] for b in ids],np.intp)
        self.operators=[]
        point=a.weights.copy()
        owned=0
        for role,src,dst,n,rev in operators:
            source=rows[src]
            target=rows[dst]
            for x,y,m in zip(source,target,n,strict=True):
                lo,hi=a.ptr[y:y+2]
                edge=int(lo)+int(np.searchsorted(a.src[lo:hi],x))
                if edge>=hi or a.src[edge]!=x or m<=0 or point[edge]!=m:
                    raise ValueError(('graded owner conflict',role,x,y))
                point[edge]=0
                owned+=1
            config=dict(PARAMETERS,chloride_mv=rev,
                        max_rate_per_contact_ms=rates.get(role,PARAMETERS['max_rate_per_contact_ms']))
            self.operators.append((source,target,n,config))
        if owned!=int(excluded.sum()):
            raise ValueError('graded count')
        self.owned=owned
        self.rows=rows
        self.vs,self.lpi,self.dn,self.vpn=vs,lpi,dn,vpn
        graph=Routes(SimpleNamespace(weights=point,ids=a.ids,src=a.src,ptr=a.ptr))
        self.outgoing=graph.columns is not None
        self.routes=graph.columns if self.outgoing else graph.csr
        self.ids=a.ids
        print('FULL_TOPOLOGY',len(a.ids),len(point),owned,graph.layout,flush=True)


class LivePoint:
    def __init__(self,topology,unit,monitor,*,transmission=None):
        self.transmission=transmission
        self.topology=topology
        self.tick=0
        self.valid=True
        self.units=unit
        self.monitor=np.asarray(monitor,np.intp)
        n=len(topology.ids)
        if unit.shape!=(n,) or not np.isfinite(unit).all():
            raise ValueError('invalid transmission')
        self.v=np.full(n,REST)
        self.g=np.zeros(n)
        self.ready=np.zeros(n,np.int64)
        self.inbox=np.zeros(n)
        self.activity=np.zeros(n,bool)
        self.queued=np.empty((DELAY,n),np.intp)
        self.count=np.zeros(DELAY,np.intp)
        self.owners=[]
        for src,dst,nc,config in topology.operators:
            owner=LaminaOrt(src,dst,nc,dt_ms=DT_MS,delay_ticks=DELAY,
                            baseline_pre_mv=REST,release_midpoint_mv=REST,**config)
            tonic=owner.baseline_delta_mv(np.full(len(owner.target_indices),REST))
            self.owners.append((owner,tonic))
        self.journal=[]
        self.volts=[]

    def advance(self,tick,drive,*,induction,observe_nodes):
        top=self.topology
        obs=np.asarray(observe_nodes)
        if (not self.valid or type(tick) is not int or self.tick!=tick or type(induction) is not int
                or induction!=0 or drive.ndim!=2 or not len(drive) or drive.dtype!=np.float64
                or drive.shape[1]!=len(self.v) or obs.ndim!=1 or obs.dtype.kind not in 'iu'
                or np.any(obs<0) or np.any(obs>=len(self.v))):
            raise ValueError('wrong clock, mode, drive or observer')
        self.valid=False
        r=top.routes
        events=np.zeros((len(drive),len(obs)),np.uint8)
        for k,stim in enumerate(drive):
            t=self.tick
            _prepare(t,top.outgoing,r.indptr,r.indices,r.data,self.units,self.queued,self.count,
                     self.activity,self.v,self.g,self.ready,self.inbox,stim)
            # All emitters see the same voltage before deliveries. A point
            # threshold was tested before adding either drive or graded kick.
            kicks=[]
            for owner,tonic in self.owners:
                dst=owner.target_indices
                step=owner.advance(t,self.v[owner.source_indices],self.v[dst])-tonic
                kicks.append((dst,step*(self.ready[dst]<=t)))
            for dst,step in reversed(kicks):
                self.v[dst]+=step
            s=t%DELAY
            fired=self.queued[s,:self.count[s]]
            if len(fired):
                self.activity[fired]=True
                events[k]=self.activity[obs]
                self.activity[fired]=False
                self.journal.extend((t,int(b)) for b in top.ids[fired])
                self.v[fired]=RESET
                self.g[fired]=0.
                self.ready[fired]=t+REFRACTORY
                if self.ready[NONREFRACTORY_ROW]==t+REFRACTORY:
                    self.ready[NONREFRACTORY_ROW]=t
            if self.transmission is not None:
                # Intervention acts on delayed point transmission only.
                # Resets, recorded emissions and graded owners see actual activity.
                self.count[s]=self.transmission.replace(t,self.queued[s],int(self.count[s]))
            self.volts.append(self.v[self.monitor])
            self.tick+=1
        self.valid=True
        return dict(spikes=events)

    def evidence(self):
        if not self.valid or not np.isfinite(self.v).all() or not np.isfinite(self.g).all():
            raise ArithmeticError('invalid point state')
        return np.array(self.journal,np.int64).reshape(-1,2),np.asarray(self.volts)
