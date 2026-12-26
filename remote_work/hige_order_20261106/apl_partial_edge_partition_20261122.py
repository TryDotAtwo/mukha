"""One-time, uniform-contact partition for a pinned candidate graph.

This is an aggregate-weight helper, not a CUDA owner or a biological model.
The caller authenticates the graph and the complete APL node list, binds all
inputs to its run manifest and ensures the two paths have the same delay.
"""
import math

import numpy as np


def partition(row,col,weight,counts,edge_ids,selected_contacts,teacher,apl_nodes,unit):
    row,col,weight,counts,edge_ids,selected_contacts,teacher,apl_nodes=(
        np.asarray(x) for x in (row,col,weight,counts,edge_ids,selected_contacts,teacher,apl_nodes))
    if type(unit) not in (int,float) or not math.isfinite(unit) or unit<=0:
        raise ValueError('expected positive finite uniform contact unit')
    unit=float(unit)
    if row.ndim!=1 or row.dtype.kind not in 'iu' or len(row)<2:
        raise ValueError('invalid CSR row')
    n=len(row)-1
    if (col.ndim!=1 or col.dtype.kind not in 'iu' or weight.ndim!=1 or weight.dtype!=np.dtype('float64') or
            counts.ndim!=1 or counts.dtype.kind not in 'iu' or len(col)!=len(weight) or len(counts)!=len(col) or
            int(row[0])!=0 or int(row[-1])!=len(col) or np.any(row[1:]<row[:-1]) or
            int(row.min())<0 or int(row.max())>len(col) or
            (len(col) and (int(col.min())<0 or int(col.max())>=n)) or
            not np.isfinite(weight).all() or (len(counts) and (int(counts.min())<1 or int(counts.max())>2**53))):
        raise ValueError('invalid CSR, weights or contact counts')
    if (edge_ids.ndim!=1 or edge_ids.dtype.kind not in 'iu' or len(edge_ids)<1 or len(edge_ids)>len(col) or
            int(edge_ids.min())<0 or int(edge_ids.max())>=len(col) or np.any(edge_ids[1:]<=edge_ids[:-1])):
        raise ValueError('expected sorted unique selected pair IDs')
    k=len(edge_ids)
    if (selected_contacts.shape!=(k,) or selected_contacts.dtype.kind not in 'iu' or
            teacher.shape!=(k,) or teacher.dtype.kind not in 'iu' or
            int(selected_contacts.min())<1 or int(teacher.min())<0 or int(teacher.max())>=n):
        raise ValueError('invalid selected counts or teachers')
    if (apl_nodes.ndim!=1 or apl_nodes.dtype.kind not in 'iu' or
            (len(apl_nodes) and (int(apl_nodes.min())<0 or int(apl_nodes.max())>=n or
                                 np.any(apl_nodes[1:]<=apl_nodes[:-1])))):
        raise ValueError('invalid APL node set')
    ids=np.array(edge_ids,dtype=np.int64,copy=True)
    total=counts[ids]
    if np.any(selected_contacts>total): raise ValueError('selected count exceeds total')
    post=np.searchsorted(row[1:],ids,side='right')
    pre=col[ids]
    if (np.isin(pre,apl_nodes).any() or np.isin(post,apl_nodes).any() or np.isin(teacher,apl_nodes).any()):
        raise ValueError('selected pair or teacher overlaps APL')
    with np.errstate(over='ignore',invalid='ignore'):
        expected=total.astype(np.float64)*unit
        local=selected_contacts.astype(np.float64)*unit
    original=weight[ids]
    if (not np.isfinite(expected).all() or not np.isfinite(local).all() or np.any(local<=0) or
            np.any(original<=0) or not np.allclose(original,expected,rtol=1e-12,atol=0.)):
        raise ValueError('selected pair is incompatible with declared uniform unit')
    full=selected_contacts==total
    local[full]=original[full]
    residual=original-local
    if np.any(residual<0) or np.any(residual[~full]<=0):
        raise ValueError('unrepresentable or negative ordinary residue')
    ordinary=weight.copy()
    ordinary[ids]=residual
    return {'edge_ids':ids,'pre':pre.copy(),'post':post.copy(),'teacher':teacher.copy(),
            'selected_contacts':selected_contacts.copy(),'total_contacts':total.copy(),
            'local_weight':local.copy(),'ordinary_weight':ordinary}
