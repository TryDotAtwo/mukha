"""Local gamma1 emission on the signed full graph. Explicit artificial profile.

One release value per selected anatomical pair. A delayed spike reads the
release computed at emission, never the present mark or a global reward.
"""
import math
from hashlib import sha256
from typing import NamedTuple

import numpy as np
from numba import njit

from remote_work.hige_order_20261106.male_cns_artificial_profile_20261122 import GROUPS, PAIRS_SHA
from remote_work.hige_order_20261106.gamma1_universal_retention_bound import _step
from .thermal_escape_replay import DT_MS, DELAY


H=DT_MS/1000
one=njit(_step)


def coefficients(params):
    def integrate(rate,decay):
        # Continuous limit for coincident exponents.
        delta=rate-decay
        return math.exp(-decay*H)*(H if not delta else -math.expm1(-delta*H)/delta)
    return np.array([(math.exp(-H/tx),math.exp(-H/tc),math.exp(-H/tm),math.exp(-H/tr),
                      -math.expm1(-H/tc),integrate(1/tx,1/tm),integrate(1/tx+1/tc,1/tm))
                    for tx,tc,tm,tr,*_ in params])


class Selection(NamedTuple):
    start: np.ndarray
    pre: np.ndarray
    selected: np.ndarray
    ring: np.ndarray


@njit(inline='always')
def contribution(pre,post,n,w,slot,local):
    full=n*w
    if local is None:
        return full
    lo,hi=local.start[post],local.start[post+1]
    if hi==lo:
        return full
    i=lo+np.searchsorted(local.pre[lo:hi],pre)
    if i==hi or local.pre[i]!=pre:
        return full
    # Preserve the ordinary residual, summation order and unit-release path.
    return full+(local.selected[i]*w)*(local.ring[slot,i]-1.)


@njit
def emit(t,induction,pre,teachers,group,params,coeff,state,ring,fired):
    row=ring[t%DELAY]
    for i in range(len(pre)):
        k=group[i]
        val,out=one(state[i],t,int(fired[pre[i]]),int(fired[teachers[i]]),
                    induction,params[k],coeff[k],H)
        for j in range(len(val)):
            if not math.isfinite(val[j]) or val[j]<0:
                raise ArithmeticError('invalid local contact state')
            state[i,j]=val[j]
        if not 0<=out<=1 or val[3]>1:
            raise ArithmeticError('invalid normalized release or resource')
        row[i]=out


class LocalGamma:
    """The clock and pending spikes belong to LivePoint. No history resets at a mode switch."""
    def __init__(self,a,topology):
        from .local_expression import partition
        roles=partition(a)
        edge,src,dst,teacher,group,selected=np.asarray(sorted(
            (e,a.lookup[p],a.lookup[y],a.lookup[b],g,s)
            for y,items in roles.items() for e,(p,b,g,s) in items.items()),np.intp).T.copy()
        if (not len(edge) or np.any(edge[1:]<=edge[:-1]) or np.any(group<0)
                or np.any(group>=len(GROUPS)) or not np.array_equal(a.ids,topology.ids)
                or not np.array_equal(topology.delivery_graph.csr.data[edge],a.weights[edge])
                or topology.continuous[np.r_[src,dst,teacher]].any()):
            raise ValueError('shared ownership, unsupported transmitter or different graph')
        start=np.r_[np.intp(0),np.cumsum(np.bincount(dst,minlength=len(a.ids)),dtype=np.intp)]
        self.route=Selection(start,src,selected,np.zeros((DELAY,len(src))))
        self.edge,self.dst,self.teacher,self.group=edge,dst,teacher,group
        self.params=GROUPS.copy()
        self.coeff=coefficients(self.params)
        self.state=np.zeros((len(src),5))
        self.state[:,3]=1.
        self.topology=topology
        self.spec=dict(profile='artificial-gamma1-signed-v1',pair_sha256=PAIRS_SHA,
                  pairs=len(src),contacts=int(selected.sum()),partial_pairs=int((selected<a.weights[edge]).sum()),
                  step_s=H,delay_ticks=DELAY,targets=sorted(roles),
                  teachers=sorted(map(int,np.unique(a.ids[teacher]))),parameters=self.params.tolist())
        self.identity=sha256(repr((self.spec,self.coeff.tolist())).encode()).hexdigest()
        for x in (edge,src,dst,teacher,group,selected,start,self.params,self.coeff):
            x.flags.writeable=False

    def advance(self,t,induction,activity):
        emit(t,induction,self.route.pre,self.teacher,self.group,self.params,self.coeff,
             self.state,self.route.ring,activity)

    def checkpoint(self):
        return self.state.copy(),self.route.ring.copy()

    def validate(self,record,pending,tick):
        if type(record) is not tuple or len(record)!=2:
            raise ValueError('missing local dynamics')
        for x,reference in zip(record,(self.state,self.route.ring),strict=True):
            if (type(x) is not np.ndarray or x.dtype!=reference.dtype or x.shape!=reference.shape
                    or not np.isfinite(x).all() or np.any(x<0)):
                raise ValueError('invalid local field')
        state,ring=record
        if np.any(state[:,3]>1) or np.any(ring>1):
            raise ValueError('invalid local resource or release')
        for s,spikes in enumerate(pending):
            live=np.isin(self.route.pre,spikes)
            if np.any(ring[s,~live]):
                raise ValueError('release without corresponding presynaptic spike')
        recent=np.isin(self.teacher,pending[(tick-1)%DELAY])
        if not np.array_equal(state[:,4],self.params[self.group,6]/H*recent):
            raise ValueError('teacher does not match prior spike frontier')

    def restore(self,record):
        self.state[:],self.route.ring[:]=record

    def summary(self):
        return dict(pending=int(np.count_nonzero(self.route.ring)),
                    positive_marks=int(np.count_nonzero(self.state[:,2])),
                    max_mark=float(self.state[:,2].max()),min_resource=float(self.state[:,3].min()))
