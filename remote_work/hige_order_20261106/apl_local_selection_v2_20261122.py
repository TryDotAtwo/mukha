"""Shared local-edge validation with explicit small and pinned-full boundaries."""
import math

import numpy as np

from apl_cuda_forest_free_off_20261122 import _validate
from apl_local_plastic_off_owner_20261122 import _coefficients

FULL_GRAPH_SHA = '9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad'


def _selection_common(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups):
    # This is the selection and validation used by the historical small owner;
    # its graph-size boundary is selected by the explicit wrapper below.
    row,col,weight,sensory,params=_validate(row,col,weight,sensory,params,graph_sha)
    ids,teachers,gids,groups=map(np.asarray,(edge_ids,teacher,group_ids,groups))
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)<1 or len(ids)>len(weight) or
            np.any(ids<0) or np.any(ids>=len(weight)) or np.any(ids[1:]<=ids[:-1])):
        raise ValueError('Local edge IDs must be unique and sorted')
    k,n=len(ids),len(sensory)
    if (teachers.shape!=(k,) or teachers.dtype.kind not in 'iu' or np.any(teachers<0) or np.any(teachers>=n) or
            gids.shape!=(k,) or gids.dtype.kind not in 'iu' or np.any(gids<0) or
            groups.ndim!=2 or groups.shape[1:]!=(7,) or not 1<=len(groups)<=65536 or
            groups.dtype.kind not in 'fiu' or np.any(gids>=len(groups))):
        raise ValueError('Invalid local group or teacher')
    groups=np.ascontiguousarray(groups,dtype=np.float64)
    if (not np.isfinite(groups).all() or np.any(groups[:,:4]<=0) or np.any(groups[:,4]<=0) or
            np.any(groups[:,4]>=1) or np.any(groups[:,5:]<0)):
        raise ValueError('Invalid local parameters')
    h=params['dt']/1000.
    if not math.isfinite(h) or h<=0 or not np.isfinite(groups[:,6]/h).all():
        raise ValueError('Invalid local time step')
    coefficients=_coefficients(groups,h)
    if not np.isfinite(coefficients).all():
        raise ValueError('Nonfinite local coefficients')
    ids=np.ascontiguousarray(ids,dtype=np.int64)
    targets=np.searchsorted(row[1:],ids,side='right')
    if np.any(targets>=n) or np.any(ids<row[targets]) or np.any(ids>=row[targets+1]):
        raise ValueError('Invalid local edge ownership')
    local_rows=np.empty(n+1,np.int32); local_rows[0]=0
    np.cumsum(np.bincount(targets,minlength=n),out=local_rows[1:])
    local_weight=np.ascontiguousarray(weight[ids],dtype=np.float64)
    ordinary=weight.copy(); ordinary[ids]=0.
    pre=np.ascontiguousarray(col[ids],dtype=np.int32)
    teachers=np.ascontiguousarray(teachers,dtype=np.int32)
    gids=np.ascontiguousarray(gids,dtype=np.uint16).view(np.int16)
    return (row,col,weight,sensory,params,ids,local_rows,local_weight,ordinary,pre,teachers,gids,groups,coefficients,h)


def selection_small(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups):
    if len(sensory)>4096 or len(weight)>1_000_000:
        raise ValueError('Diagnostic owner is limited to the small graph')
    return _selection_common(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups)


def selection_full(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups):
    if (graph_sha != FULL_GRAPH_SHA or np.shape(row) != (167217,) or np.shape(col) != (25587572,) or
            np.shape(weight) != (25587572,) or np.shape(sensory) != (167216,) or
            np.shape(edge_ids) != (1692,) or np.shape(teacher) != (1692,) or
            np.shape(group_ids) != (1692,)):
        raise ValueError('Pinned full-graph local selection geometry differs')
    return _selection_common(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups)
