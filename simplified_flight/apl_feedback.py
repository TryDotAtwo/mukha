"""Early local APL feedback for the signed flight path.

One weighted contribution per contact. Absolute clock is held by LivePoint.
The late KC response has already excluded this fast-only hypothesis as a
physiological description of 500-ms inhibition. No point spikes from APL.
"""
import math
import numpy as np
from numba import njit

from .apl_cable import (solve, MAPPING, VOXEL_M, RM_OVER_RA_M, RA_OHM_M,
                        CM_F_M2, PA_PER_UNIT, RELEASE_SPAN_MV)
from .thermal_escape_replay import DT_MS,TAU_S_MS,DELAY,B


RELEASE=-math.expm1(-DT_MS/TAU_S_MS)
CONFIG=('early-local-apl-v1',MAPPING,VOXEL_M,RM_OVER_RA_M,RA_OHM_M,CM_F_M2,
        PA_PER_UNIT,RELEASE_SPAN_MV,RELEASE)


@njit
def outgoing(v,ring,unit,destination,internal_row,lo,hi,frac,inbox,local):
    # Read old slot before emitting its replacement; all arbors read old V.
    for i in range(len(ring)):
        x=unit*ring[i]
        row=internal_row[i]
        if row>=0:local[row]=x
        else:inbox[destination[i]]+=x
        depol=(1.-frac[i])*v[lo[i]]+frac[i]*v[hi[i]]
        ring[i]=RELEASE*min(1.,max(0.,depol/RELEASE_SPAN_MV))


@njit
def incoming(g,activity,unit,origin,internal_row,lo,hi,frac,local):
    for j in range(len(g)):g[j]*=B
    for i in range(len(origin)):
        row=internal_row[i]
        if row>=0:value=local[row]
        else:
            src=origin[i]
            if not activity[src]:continue
            value=unit[src]
        g[lo[i]]+=value*(1.-frac[i])
        g[hi[i]]+=value*frac[i]


class LocalFeedback:
    def __init__(self,assembly,unit):
        boundary,physical=assembly
        self.cells=tuple(sorted(physical))
        self.indices=np.array(self.cells,dtype=np.intp)
        self.units=unit
        if any(unit[i]>=0 for i in self.cells):
            raise ValueError('signed local APL hypothesis requires inhibitory APLs')
        is_inner=np.isin(boundary.source_pre,self.indices)&np.isin(boundary.source_post,self.indices)
        inner=np.full(len(is_inner),-1,dtype=np.int64)
        inner[is_inner]=np.arange(int(is_inner.sum()))
        self.internal=np.zeros(int(is_inner.sum()))
        self.active=np.zeros(boundary.node_count,bool)
        self.factors=[]
        self.in_routes=[]
        self.out_routes=[]
        self.state=[]
        for cell in self.cells:
            tree=physical[cell]
            self.factors.append(tree.factor(DT_MS))
            for side,remote,routes in (('pre',boundary.source_post,self.out_routes),
                                        ('post',boundary.source_pre,self.in_routes)):
                r=boundary.group_rows[cell,side]
                p=boundary.projected[cell,side]
                routes.append((remote[r],inner[r],p.parent,p.child,p.fraction))
            n=len(boundary.group_rows[cell,'pre'])
            self.state.append((np.zeros(len(tree.parent)),np.zeros(len(tree.parent)),
                               np.zeros((DELAY,n))))
        self.tick=0

    def advance(self,tick,arrived,inbox):
        if tick!=self.tick:raise ValueError('local APL clock')
        self.active[arrived]=True
        if self.active[self.indices].any():raise ValueError('point APL event')
        for i,cell in enumerate(self.cells):
            v,g,q=self.state[i]
            outgoing(v,q[tick%DELAY],self.units[cell],*self.out_routes[i],inbox,self.internal)
        # Both queues must be consumed before any postsynaptic integration.
        for i,cell in enumerate(self.cells):
            v,g,q=self.state[i]
            order,parent,axial,diag,mass=self.factors[i]
            v[:]=mass*v+PA_PER_UNIT*g
            solve(v,order,parent,axial,diag)
            incoming(g,self.active,self.units,*self.in_routes[i],self.internal)
            if not np.isfinite(v).all() or not np.isfinite(g).all():
                raise ArithmeticError(('nonfinite cable',tick,cell))
        self.active[arrived]=False
        self.tick+=1

    def checkpoint(self,tick):
        if tick!=self.tick:raise ValueError('local APL snapshot clock')
        return tuple(tuple(x.copy() for x in group) for group in self.state)

    def restore(self,tick,values):
        if type(values) is not tuple or len(values)!=len(self.cells):
            raise ValueError('incomplete APL state')
        fresh=[]
        for group,templates in zip(values,self.state,strict=True):
            if type(group) is not tuple or len(group)!=len(templates):
                raise ValueError('incomplete arbor state')
            for x,ref in zip(group,templates,strict=True):
                if (type(x) is not np.ndarray or x.dtype!=ref.dtype or
                    x.shape!=ref.shape or not np.isfinite(x).all()):
                    raise ValueError('bad local field')
            q=group[-1]
            if np.any(q<0) or np.any(q>RELEASE) or np.any(q[tick:]):
                raise ValueError('invalid local pending release')
            fresh.append(tuple(x.copy() for x in group))
        self.state=fresh
        self.tick=tick
        self.active.fill(False)
        self.internal.fill(0.)
