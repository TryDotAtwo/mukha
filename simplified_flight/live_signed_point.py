"""Full anatomy with optional local contact state, physical inputs only.

All state belongs to one episode. The optional gamma1 dynamics read
only emitted spikes. The controller cannot access flight telemetry.
"""
from copy import copy,deepcopy
from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace
from time import perf_counter_ns
from .delivery_choice import Delivery

import numpy as np
from numba import njit

from .active_visual_transfer import layouts
from .active_vs_transfer import extended
from .lamina_ort import LaminaOrt
from .point_frontier import Routes
from .live_gamma1 import contribution
from .retinal_vertical import GRAPH_ID, PARAMETERS
from .thermal_escape_replay import A,B,C,REST,RESET,REFRACTORY,THRESHOLD,DT_MS,DELAY


@njit
def _prepare(t,outgoing,ptr,other,w,unit,queued,count,activity,v,g,ready,inbox,stimulus,continuous,external=None,local=None,project_current=False):
    s=t%DELAY
    if count[s]:
        if outgoing:
            for k in range(count[s]):
                i=queued[s,k]
                if unit[i]:
                    for e in range(ptr[i],ptr[i+1]):
                        inbox[other[e]]+=contribution(i,other[e],w[e],unit[i],s,local)
        else:
            # Incoming CSR needs no full transpose. Retain canonical order.
            for k in range(count[s]):
                activity[queued[s,k]]=True
            for i in range(len(v)):
                for e in range(ptr[i],ptr[i+1]):
                    j=other[e]
                    if activity[j] and unit[j]:
                        inbox[i]+=contribution(j,i,w[e],unit[j],s,local)
            for k in range(count[s]):
                activity[queued[s,k]]=False
    count[s]=0
    for j in range(len(v)):
        if not np.isfinite(stimulus[j]):
            raise ValueError('nonfinite physical drive')
        if external is not None and external[j]:
            if ready[j] or stimulus[j] or (not project_current and (inbox[j] or g[j])):
                raise ValueError('external receptor received unsupported point input')
            if project_current:
                g[j]=B*g[j]+inbox[j]
                inbox[j]=0.
            continue
        if t>=ready[j]:
            v[j]=REST+A*(v[j]-REST)+C*g[j]
            if v[j]>THRESHOLD and not continuous[j]:
                queued[s,count[s]]=j
                count[s]+=1
            g[j]=B*g[j]+inbox[j]
            v[j]+=stimulus[j]
        inbox[j]=0.


class Topology:
    """Bind once. Every replaced pair has one graded owner."""
    def __init__(self,a,paths,vision,labels,*,apl_map=None,on_path='point',l2_return_to=None,relay_offsets_mv=None,
                 vertical='historical'):
        if vertical=='bilateral' and on_path=='relay':
            from .bilateral_vertical import bilateral
            paths,combined=bilateral(a,paths,labels)
        elif vertical=='historical':
            combined=extended(a,paths,labels)
        else:
            raise ValueError('unknown vertical path or missing nonspiking relay')
        self.vertical=vertical
        vs,lpi,dn,extension,rates,vpn=combined
        if relay_offsets_mv is not None and on_path!='relay':
            raise ValueError('voltage offsets apply only to the nonspiking relay')
        self.on_path=on_path
        self.on_edges=()
        if on_path in ('direct','relay'):
            from .l1_on import direct
            transfer,rate=direct(a,labels)
            self.on_edges=tuple(transfer[1])
            extension=extension+[transfer]
            rates[transfer[0]]=rate
        elif on_path!='point':
            raise ValueError('unknown L1 transmission')
        ids,_,_,operators,_,excluded=layouts(a,paths,vision.body_ids,extend=extension)
        rows=np.array([a.lookup[b] for b in ids],np.intp)
        self.operators=[]
        self.roles=[]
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
            self.roles.append(role)
        if owned!=int(excluded.sum()):
            raise ValueError('graded count')
        self.continuous=np.zeros(len(a.ids),bool)
        if on_path=='relay':
            from .l1_on import relay_outputs
            self.continuous,operator=relay_outputs(a,labels,point,offsets_mv=relay_offsets_mv)
            self.operators.append(operator)
            self.roles.append("Mi1_Tm3_outputs")
            owned+=len(operator[0])
        self.continuous.flags.writeable=False
        self.apl=None
        if apl_map is not None:
            from .apl_cable import bind
            self.apl=bind(a,apl_map)
            boundary,physical=self.apl
            if (any(np.isin(np.asarray(key),list(physical)).any()
                    for op in self.operators for key in op[:2]) or
                not np.array_equal(point[boundary.edge_id],boundary.edge_count)):
                raise ValueError('APL contact owner conflict')
            point[boundary.edge_id]=0
            owned+=len(boundary.edge_id)
        self.l2_return=None
        if l2_return_to is not None:
            if on_path!='relay':
                raise ValueError('the molecular return requires the graded relay profile')
            from .l2_receptor_return import bind_return
            self.l2_return=bind_return(a,vision,labels,point,l2_return_to)
            owned+=len(self.l2_return[1])
        self.owned=owned
        self.rows=rows
        self.vs,self.lpi,self.dn,self.vpn=vs,lpi,dn,vpn
        graph=Routes(SimpleNamespace(weights=point,ids=a.ids,src=a.src,ptr=a.ptr),defer=True)
        self.delivery_graph=graph
        self.outgoing=False
        self.routes=graph.csr
        self.ids=a.ids
        print('FULL_TOPOLOGY',len(a.ids),len(point),owned,'deferred',flush=True)


@dataclass(frozen=True)
class PointState:
    identity: str
    tick: int
    v: np.ndarray
    g: np.ndarray
    ready: np.ndarray
    pending: tuple
    graded: tuple


@dataclass(frozen=True)
class SpatialPointState(PointState):
    apl: tuple


@dataclass(frozen=True)
class RetinalPointState(PointState):
    retina: tuple


@dataclass(frozen=True)
class LocalRetinalPointState(RetinalPointState):
    local: tuple


@dataclass(frozen=True)
class SpatialRetinalPointState(RetinalPointState):
    apl: tuple
    local: tuple | None


def projected_identity(identity,profile):
    return sha256(repr((identity,tuple(profile))).encode('ascii')).hexdigest()


class LivePoint:
    def __init__(self,topology,unit,monitor,*,transmission=None,retina=None,local=None):
        self.transmission=transmission
        self.topology=topology
        self.tick=0
        self.valid=True
        self.units=np.array(unit,dtype=np.float64,copy=True,order="C")
        self.units.flags.writeable=False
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
        # Published() has already checked the graph. Bind changing model
        # parameters once, not the full adjacency on every window.
        config=(GRAPH_ID,A,B,C,REST,RESET,THRESHOLD,REFRACTORY,DT_MS,DELAY,
                'point-refractory-all-v2',tuple(o.config_sha256 for o,_ in self.owners))
        signature=sha256(repr(config).encode('utf8'))
        signature.update(self.units.astype('<f8',copy=False))
        self.joint=None
        if topology.on_path=='relay':
            from .joint_graded import JointGraded
            self.joint=JointGraded(self.owners,topology.operators)
            signature.update(b'nonspiking-joint-tonic-v1')
            signature.update(topology.continuous)
            if self.transmission is not None:
                raise ValueError('external point replacement cannot attest nonspiking outputs')
        self.feedback=None
        if topology.apl is not None:
            from .apl_feedback import LocalFeedback,CONFIG
            self.feedback=LocalFeedback(topology.apl,self.units)
            if np.isin(self.monitor,self.feedback.indices).any():
                raise ValueError('a distributed APL requires an explicit spatial observer')
            signature.update(repr(CONFIG).encode('utf8'))
        if (getattr(topology,'l2_return',None) is not None)!=getattr(retina,'uses_l2_return',False):
            raise ValueError('retinal return topology and membrane owner must match')
        self.retina=retina
        self.external=None
        if retina is not None:
            if self.joint is None:
                raise ValueError('molecular forward test requires the graded relay')
            self.external=retina.bind(topology)
            if self.feedback is not None:
                # Never infer a receptor current or a nonspiking input
                # from an APL boundary supporting point neighbors only.
                boundary=topology.apl[0]
                if (self.external[boundary.edge_pre].any() or self.external[boundary.edge_post].any()
                        or topology.continuous[boundary.edge_pre].any()):
                    raise ValueError('APL requires a different receptor or graded input operator')
            signature.update(retina.identity.encode())
        self.local=local
        if local is not None:
            if (local.topology is not topology or retina is None or self.transmission is not None
                    or self.external[np.r_[local.route.pre,local.dst,local.teacher]].any()):
                raise ValueError('incompatible local contact owner')
            signature.update(local.identity.encode())
        self.identity=signature.hexdigest()
        self.retinal_profile=getattr(retina,'retinal_profile',None)
        if self.retinal_profile is not None:
            self.identity=projected_identity(self.identity,self.retinal_profile)
        self.delivery=None
        if getattr(topology,'delivery_graph',None) is not None:
            g=topology.delivery_graph
            context=(self.identity,g.csr.shape,g.csr.nnz,g.csr.data.dtype.str,
                     g.csr.indices.dtype.str,g.csr.indptr.dtype.str,self.external is not None)
            self.delivery=Delivery(g,context)

    def plan_delivery(self,end,*,reserve=0,folder=None,measurements=None,record_ticks=None):
        if self.delivery is not None:
            if folder is not None:
                self.delivery.profiles(folder)
            # Future monitor rows and the contiguous export both coexist.
            rows=end-self.tick if record_ticks is None else record_ticks
            if type(rows) is not int or not 0<rows<=end-self.tick:
                raise ValueError('invalid retained monitor horizon')
            reserved=reserve+rows*len(self.monitor)*self.v.itemsize*2
            self.delivery.plan(self.tick,end,reserve=reserved,measurements=measurements)

    def checkpoint(self):
        if self.transmission is not None or not self.valid:
            raise ValueError('invalid state or externally substituted transmissions')
        if any(o.tick!=self.tick for o,_ in self.owners):
            raise ValueError('unsynchronized graded operators')
        point=(self.identity,self.tick,self.v.copy(),self.g.copy(),self.ready.copy(),
                          tuple(row[:n].copy() for row,n in zip(self.queued,self.count,strict=True)),
                          tuple(o.checkpoint() for o,_ in self.owners))
        if self.feedback is not None and self.retina is not None:
            return SpatialRetinalPointState(*point,self.retina.checkpoint(self.tick),
                    self.feedback.checkpoint(self.tick),self.local.checkpoint() if self.local is not None else None)
        if self.local is not None:
            return LocalRetinalPointState(*point,self.retina.checkpoint(self.tick),self.local.checkpoint())
        if self.retina is not None:
            return RetinalPointState(*point,self.retina.checkpoint(self.tick))
        if self.feedback is None:return PointState(*point)
        return SpatialPointState(*point,self.feedback.checkpoint(self.tick))

    def restore(self,state):
        schema=SpatialPointState if self.feedback is not None else PointState
        if self.retina is not None:schema=RetinalPointState
        if self.local is not None:schema=LocalRetinalPointState
        if self.feedback is not None and self.retina is not None:
            schema=SpatialRetinalPointState
        if (type(state) is not schema or self.transmission is not None or
            state.identity!=self.identity or type(state.tick) is not int or state.tick<0 or
            len(state.graded)!=len(self.owners) or len(state.pending)!=DELAY):
            raise ValueError('incorrect point context')
        for value,prototype in ((state.v,self.v),(state.g,self.g),(state.ready,self.ready)):
            if (not isinstance(value,np.ndarray) or value.dtype!=prototype.dtype or
                value.shape!=prototype.shape or not np.isfinite(value).all()):
                raise ValueError('invalid neuron field')
        if np.any(state.ready<0) or np.any(state.ready>=state.tick+REFRACTORY):
            raise ValueError('refractory time outside state')
        for s,ids in enumerate(state.pending):
            if (not isinstance(ids,np.ndarray) or ids.dtype!=self.queued.dtype or ids.ndim!=1
                    or len(ids)>len(self.v) or (len(ids)>0 and
                        (ids[0]<0 or ids[-1]>=len(self.v) or s>=state.tick or np.any(ids[1:]<=ids[:-1])))):
                raise ValueError('invalid delay frontier')
            if len(ids):
                # Reset blocks every point cell until its own ready tick.
                emitted=state.tick-1-((state.tick-1-s)%DELAY)
                if DELAY<=REFRACTORY and np.any(state.ready[ids]!=emitted+REFRACTORY):
                    raise ValueError('pending event does not match last spike time')
        mask=self.topology.continuous
        if self.external is not None:
            mask=mask|self.external
            if self.retinal_profile is None and np.any(state.g[self.external]):
                raise ValueError('point trace in molecular cell')
        if np.any(state.ready[mask]) or any(mask[q].any() for q in state.pending):
            raise ValueError('nonspiking cells cannot be refractory or queued')
        if self.local is not None:
            self.local.validate(state.local,state.pending,state.tick)
        elif getattr(state,'local',None) is not None:
            raise ValueError('unexpected contact state')
        owners=[]
        for item,(owner,tonic) in zip(state.graded,self.owners,strict=True):
            clone=deepcopy(owner)
            clone.restore(item)
            if clone.tick!=state.tick: raise ValueError('graded time mismatch')
            owners.append((clone,tonic))
        if self.feedback is not None:
            ii=self.feedback.indices
            if (np.any(state.v[ii]!=REST) or np.any(state.g[ii]) or np.any(state.ready[ii])
                    or any(np.isin(ids,ii).any() for ids in state.pending)):
                raise ValueError('inactive point columns contain APL state')
            # Keep the previous arbor state until the complete retinal
            # packet, including its return channels, has been accepted.
            staged_feedback=copy(self.feedback)
            staged_feedback.restore(state.tick,state.apl)
        if self.retina is not None:
            self.retina.restore(state.tick,state.retina,state.v)
        if self.feedback is not None:
            self.feedback=staged_feedback
        if self.local is not None:
            self.local.restore(state.local)
        self.v[:]=state.v
        self.g[:]=state.g
        self.ready[:]=state.ready
        self.owners=owners
        for s,ids in enumerate(state.pending):
            self.queued[s,:len(ids)]=ids
            self.count[s]=len(ids)
        self.inbox.fill(0.)
        self.activity.fill(False)
        self.journal.clear()
        self.volts.clear()
        self.tick=state.tick
        if self.delivery is not None:
            self.delivery.chosen=None
            self.delivery.observation=None
            self.delivery.end=None
        self.valid=True

    def advance(self,tick,drive,*,induction,observe_nodes,light=None):
        top=self.topology
        obs=np.asarray(observe_nodes)
        if (not self.valid or type(tick) is not int or self.tick!=tick or type(induction) is not int
                or (induction!=0 and (induction!=1 or self.local is None))
                or drive.ndim!=2 or not len(drive) or drive.dtype!=np.float64
                or drive.shape[1]!=len(self.v) or obs.ndim!=1 or obs.dtype.kind not in 'iu'
                or np.any(obs<0) or np.any(obs>=len(self.v))):
            raise ValueError('wrong clock, mode, drive or observer')
        if self.feedback is not None:
            ii=self.feedback.indices
            if np.any(drive[:,ii]) or np.isin(obs,ii).any():
                raise ValueError('direct point drive and point readout forbidden for APL')
        if self.retina is not None:
            self.retina.check(tick,drive,light)
        elif light is not None:
            raise ValueError('no molecular owner')
        policy=self.delivery
        if policy is not None and policy.end is not None and tick+len(drive)>policy.end:
            raise ValueError('requested delivery beyond declared simulation window')
        self.valid=False
        events=np.zeros((len(drive),len(obs)),np.uint8)
        for k,stim in enumerate(drive):
            t=self.tick
            if self.feedback is not None:
                s=t%DELAY
                self.feedback.advance(t,self.queued[s,:self.count[s]],self.inbox)
            timed=False
            if policy is None:
                outgoing,r=top.outgoing,top.routes
            else:
                if policy.chosen is None and self.count[t%DELAY]:
                    timed=policy.select(t,self.count)
                outgoing=policy.chosen=='outgoing'
                r=policy.graph.columns if outgoing else policy.graph.csr
            if self.retinal_profile is not None:
                # g is the signed drive at the start of t. The incoming
                # batch will enter the molecular membrane at t+1.
                self.retina.take_point_trace(self.g)
            if timed:
                before=perf_counter_ns()
            _prepare(t,outgoing,r.indptr,r.indices,r.data,self.units,self.queued,self.count,
                     self.activity,self.v,self.g,self.ready,self.inbox,stim,top.continuous,self.external,
                     self.local.route if self.local is not None else None,self.retinal_profile is not None)
            if timed:
                policy.update(t,perf_counter_ns()-before)
            if self.retina is not None:
                self.retina.advance(t,light[k],self.v)
            # All emitters see the same voltage before deliveries. A point
            # threshold was tested before adding either drive or graded kick.
            if self.joint is not None:
                self.joint.deliver(t,self.owners,self.v,self.ready)
                if self.retina is not None:
                    self.retina.no_return(self.v)
            else:
                kicks=[]
                for owner,tonic in self.owners:
                    dst=owner.target_indices
                    step=owner.advance(t,self.v[owner.source_indices],self.v[dst])-tonic
                    kicks.append((dst,step*(self.ready[dst]<=t)))
                for dst,step in reversed(kicks):
                    self.v[dst]+=step
            s=t%DELAY
            fired=self.queued[s,:self.count[s]]
            self.activity[fired]=True
            if self.local is not None:
                self.local.advance(t,induction,self.activity)
            if len(fired):
                events[k]=self.activity[obs]
                self.activity[fired]=False
                self.journal.extend((t,int(b)) for b in top.ids[fired])
                self.v[fired]=RESET
                self.g[fired]=0.
                self.ready[fired]=t+REFRACTORY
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
