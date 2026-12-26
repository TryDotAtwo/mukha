"""The geometry and passive electrical hypothesis for the two published APLs."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from numba import njit

from .apl_projection import skeleton
from .thermal_escape_replay import DT_MS

# These modules use sibling imports in the historical reference runner.
_ref=Path(__file__).resolve().parents[1]/'remote_work'/'hige_order_20261106'
sys.path.insert(0,str(_ref))
try:
    from apl_morphology_cable import geometry
    from apl_passive_forest import PassiveForest
    from apl_graph_routing import Boundary
finally:
    sys.path.remove(str(_ref))

MAPPING='bb08ddce2cc9bd5b517487f7a457df09eab9dc27b7c91bd2a27aec9bfc7bd5ed'
# Only the ratio has an APL spatial constraint (Amin et al.). The other
# values are the previous engineering profile, not fitted to physiology.
VOXEL_M=8.e-9
RM_OVER_RA_M=.025
RA_OHM_M=.3
CM_F_M2=.01
PA_PER_UNIT=2.
RELEASE_SPAN_MV=10.


@dataclass
class Arbor:
    parent: np.ndarray
    axial: np.ndarray
    order: np.ndarray
    cap_pf: np.ndarray
    leak_ns: np.ndarray

    def factor(self,dt_ms):
        mass=np.zeros_like(self.leak_ns) if dt_ms is None else self.cap_pf/dt_ms
        diagonal=mass+self.leak_ns+self.axial
        has=self.parent>=0
        np.add.at(diagonal,self.parent[has],self.axial[has])
        for j in reversed(self.order):
            p=self.parent[j]
            if p>=0:diagonal[p]-=self.axial[j]*self.axial[j]/diagonal[j]
        if np.any(diagonal<=0) or not np.isfinite(diagonal).all():
            raise ArithmeticError('passive factor')
        return self.order,self.parent,self.axial,diagonal,mass


@njit
def solve(rhs,order,parent,axial,diagonal):
    for i in range(len(order)-1,-1,-1):
        j=order[i]
        p=parent[j]
        if p>=0:rhs[p]+=axial[j]*rhs[j]/diagonal[j]
    for j in order:
        p=parent[j]
        if p>=0:rhs[j]+=axial[j]*rhs[p]
        rhs[j]/=diagonal[j]


def bind(a,path):
    path=Path(path)
    if sha256(path.read_bytes()).hexdigest()!=MAPPING:
        raise ValueError('unknown APL mapping')
    with np.load(path,allow_pickle=False) as src: z={k:src[k] for k in src.files}
    indices=z['apl_graph_indices']
    if (not np.array_equal(a.ids[indices],z['apl_body_ids']) or
            set(int(a.ids[i]) for i in indices)!={b for b,k in a.kind.items() if k=='APL'}):
        raise ValueError('APL graph identity')
    edge=z['edge_id']
    expected=np.isin(a.src,indices)
    for i in indices:expected[a.ptr[i]:a.ptr[i+1]]=True
    if not (np.array_equal(edge,np.flatnonzero(expected)) and
            np.array_equal(a.src[edge],z['edge_pre']) and
            np.array_equal(np.searchsorted(a.ptr,edge,side='right')-1,z['edge_post']) and
            np.array_equal(a.weights[edge],z['edge_count'])):
        raise ValueError('APL partition differs')
    physical={};forests={};projections={}
    for ix in indices:
        i=int(ix)
        b=int(a.ids[i])
        parent,xyz,radius=skeleton(b)
        values=geometry(parent,xyz,radius,VOXEL_M,RA_OHM_M,RM_OVER_RA_M*RA_OHM_M,CM_F_M2)
        tree=PassiveForest(parent,values['axial_ns'])
        physical[i]=Arbor(parent,tree.axial,np.asarray(tree.order),values['cap_pf'],values['leak_ns'])
        forests[i]=tree
        for side in ('pre','post'):
            projections[i,side]={k:z[f'{b}_{side}_{k}'] for k in ('source_row','child','fraction')}
    boundary=Boundary(node_count=len(a.ids),forests=forests,projections=projections,
        **{k:z[k] for k in ('edge_id','edge_pre','edge_post','edge_count','source_row','source_pre','source_post')})
    if not np.array_equal(boundary.edge_id[boundary.row_edge],z['contact_edge']):
        raise ValueError('wrong source assignment')
    return boundary,physical
