"""Static contact transfer versus the latest possible direct post-train inhibition."""
from collections import Counter
from decimal import Decimal as D,localcontext,ROUND_CEILING
from pathlib import Path
import json
import math

import numpy as np
from numba import njit
from pyarrow.feather import read_table
from scipy import sparse

from .apl_cable import bind,solve,PA_PER_UNIT,RELEASE_SPAN_MV,MAPPING,RM_OVER_RA_M
from .thermal_escape_replay import DT_MS,TAU_S_MS,DELAY,A,B,C
from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry


def kc_groups(a,root):
    col=read_table(root/'nodes.feather',columns=['bodyId','class']).to_pydict()
    cells={int(b) for b,c in zip(col['bodyId'],col['class'],strict=True) if c=='Kenyon_Cell'}
    # The same family prefixes and unresolved category as the graph audit.
    def family(t):
        for pre,group in (('KCg','gamma'),('KCab','alpha_beta'),("KCa'b'",'alpha_prime_beta_prime')):
            if (t or '').startswith(pre):return group
        return 'unresolved'
    kc=np.asarray(sorted(a.lookup[b] for b in cells),np.int64)
    return kc,np.array([family(a.kind[int(a.ids[i])]) for i in kc])


def tail_bound(maxin,maxout,weight,physical):
    # Linear time-invariant direct KC->APL->same KC. Ignore all negative
    # self/cross currents at APL for the upper envelope. No renewed driving.
    # Round the nonnegative recurrences upward for the represented constants.
    minimum=min(float(f.leak_ns.min()) for f in physical.values())
    ratio=max(float(np.max(f.cap_pf/f.leak_ns)) for f in physical.values())
    if minimum<=0:raise ArithmeticError('zero leak')
    with localcontext() as ctx:
        ctx.rounding=ROUND_CEILING
        a,b,c=map(D,(A,B,C))
        factor=D(-math.expm1(-DT_MS/TAU_S_MS))
        # max(C/G)/(max(C/G)+dt) is bounded above by 1/(1+dt/max(C/G)).
        # Enclose the computed maximum and round the denominator down.
        tau=D(float(np.nextafter(ratio,np.inf)))
        with localcontext() as lower:
            from decimal import ROUND_FLOOR
            lower.rounding=ROUND_FLOOR
            denom=1+D(DT_MS)/tau
            den_a=1-a;den_b=1-b
        alpha=1/denom
        with localcontext() as lower:
            lower.rounding=ROUND_FLOOR
            den_alpha=1-alpha
        unit=D(float(weight))
        # Worst case for any 3..15 spike train, at any ordering.
        current=15*int(maxin)*unit*D(PA_PER_UNIT)
        vmax=current/D(minimum)/den_alpha
        out=int(maxout)*unit*factor
        syn=out/den_b
        v=c*syn/den_a
        initial=v
        pending=[D(1)]*DELAY
        for t in range(round(500./DT_MS)):
            r=min(D(1),vmax/D(RELEASE_SPAN_MV))
            old=pending[t%DELAY]
            pending[t%DELAY]=r
            v=a*v+c*syn
            syn=b*syn+out*old
            vmax=alpha*vmax+current/D(minimum)
            if t>=DELAY:current*=b
        return dict(max_input_contacts=int(maxin),max_output_contacts=int(maxout),
                    cell_tau_ms=str(tau),min_leak_ns=str(minimum),max_before_mv=str(initial),
                    max_after_mv=str(v),bound_horizon_ms=500,scaling=weight)


def contact_matrix(boundary,idx,side,kc):
    where=boundary.group_rows[idx,side]
    projection=boundary.projected[idx,side]
    other=(boundary.source_pre if side=='post' else boundary.source_post)[where]
    selected=np.isin(other,kc)
    rows=np.searchsorted(kc,other[selected])
    lo,hi=projection.parent[selected],projection.child[selected]
    u=projection.fraction[selected]
    return sparse.csr_matrix((np.r_[1.-u,u],(np.r_[rows,rows],np.r_[lo,hi])),
            shape=(len(kc),projection.n))


@njit
def direct(order,parent,axial,diag,in_ptr,in_col,in_w,out_ptr,out_col,out_w):
    result=np.zeros(len(in_ptr)-1)
    v=np.empty(len(parent))
    for i in range(len(result)):
        if in_ptr[i]==in_ptr[i+1] or out_ptr[i]==out_ptr[i+1]:continue
        v.fill(0.)
        for j in range(in_ptr[i],in_ptr[i+1]):v[in_col[j]]+=in_w[j]
        solve(v,order,parent,axial,diag)
        for j in range(out_ptr[i],out_ptr[i+1]):result[i]+=out_w[j]*v[out_col[j]]
    return result


def by_component(tree,x,y):
    component=np.empty(len(tree.order),np.int64)
    for j in tree.order:
        p=tree.parent[j]
        component[j]=j if p<0 else component[p]
    total=np.zeros(x.shape[0])
    attached=np.zeros_like(total)
    for root in np.unique(component):
        idx=component==root
        i=np.asarray(x[:,idx].sum(1)).ravel()
        o=np.asarray(y[:,idx].sum(1)).ravel()
        attached+=i*o
        total+=i*o/tree.leak_ns[idx].sum()
    return total,attached


def main():
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,_,_=published(root)
    b,physical=bind(a,Path('parent/apl.npz'))
    spec,labels,_=chemistry(a,root)
    kc,groups=kc_groups(a,root)
    print('PROJECTION',len(b.source_row),len(b.edge_id),Counter(groups),[labels[i] for i in physical])
    if any(labels[i]!='gaba' for i in physical):raise ArithmeticError('check APL recurrent signs')
    X=np.bincount(b.source_pre,minlength=len(a.ids))[kc]
    Y=np.bincount(b.source_post,minlength=len(a.ids))[kc]
    # Assume every input excitatory even if its consensus is not known.
    bounds={}
    for name,weight in [('old_artificial',.02),('signed_candidate',spec['weight_mv_per_contact'])]:
        bounds[name]={}
        for family in sorted(set(groups)):
            idx=groups==family
            row=tail_bound(X[idx].max(),Y[idx].max(),weight,physical)
            bounds[name][family]=row
            print('BOUND',name,family,row['max_input_contacts'],row['max_output_contacts'],row['max_after_mv'])
    data=dict(kc=a.ids[kc],family=groups)
    result={}
    for i,tree in physical.items():
        body=str(a.ids[i])
        x=contact_matrix(b,i,'post',kc)
        y=contact_matrix(b,i,'pre',kc)
        order,parent,axial,diag,_=tree.factor(None)
        gain=direct(order,parent,axial,diag,x.indptr,x.indices,x.data,y.indptr,y.indices,y.data)
        equip,paired=by_component(tree,x,y)
        ni=np.asarray(x.sum(1)).ravel()
        no=np.asarray(y.sum(1)).ravel()
        if np.any(gain<0) or not np.isfinite(gain).all():raise ArithmeticError('bad conductance transfer')
        for name,val in [('local',gain),('uniform',equip),('in',ni),('out',no),('connected',paired)]:
            data[body+'_'+name]=val
        result[body]={}
        for family in sorted(set(groups)):
            # Use the union of contacts, including zeros and one-way connections.
            idx=(groups==family)&((ni>0)|(no>0))
            if not np.any(idx):continue
            n=int(idx.sum())
            g=float(gain[idx].mean())
            h=float(equip[idx].mean())
            loss=float(1.-paired[idx].sum()/np.sum(ni[idx]*no[idx])) if np.any(paired[idx]) else None
            result[body][family]=dict(n=n,reciprocal=int(((ni>0)&(no>0)&idx).sum()),
                connected=int(((paired>0)&idx).sum()),mean_local=g,mean_uniform=h,
                fraction_unconnected_pairs=loss)
            print('GAIN',body,family,n,g,h,loss,flush=True)
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'apl_response.npz',**data)
    meta=dict(graph=GRAPH_ID,mapping=MAPPING,ratio_m=RM_OVER_RA_M,
              current_units='sum of sampled mV for 1 pA per KC input contact at DC',
              spatial=result,direct_bounds=bounds,physiology_validated=False)
    (out/'apl_response.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
