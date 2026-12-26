"""Resolve CT1 input and output sites for the vertical T5 population.

Sources are the MaleCNS v1.0 contact shards and the CT1 reconstruction.
The path attenuation operator is a localization hypothesis. It neither
measures a conductance nor replaces the rest of the brain.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .flight_vision import _angles_deg
from .retinal_vertical import GRAPH_ID, published, t5_inputs
from .t5_ct1_cable_check import SWC_SHA, UM_PER_VOXEL
from .t5_ct1_contacts import CT1, Source, TM_FAMILIES, confident
from .t5_ct1_local import CT1_LENGTHS_UM


SWC='https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-swc/10009.swc'


def read_contacts(anat,ids):
    obj=Source()
    active={i:n for i,e,n in anat.inputs(CT1) if anat.kind[i] in TM_FAMILIES}
    effect={b:n for b in ids for pre,e,n in anat.inputs(b) if pre==CT1}
    def chosen(role,key,expected):
        raw,_=obj.related(role,CT1)
        rows=raw[np.isin(raw[key],list(expected)) & confident(raw)]
        found=Counter(map(int,rows[key]))
        if found!=Counter(expected):
            raise ValueError((role,[(b,n,found[b]) for b,n in expected.items() if n!=found[b]][:5]))
        print('VALIDATED',role,len(rows),len(found),flush=True)
        return rows
    aff=chosen('body_post','body_pre_u32',active)
    eff=chosen('body_pre','body_post_u32',effect)
    data=np.vstack([aff['post_xyz'],eff['pre_xyz']]).astype(float)
    if not np.isfinite(data).all() or not len(aff) or not len(eff):
        raise ValueError('bad CT1 locations')
    return (data,aff['body_pre_u32'].astype(int),eff['body_post_u32'].astype(int),
            dict(generations={k:v['generation'] for k,v in obj.shards.items()},
                source_bytes=obj.transfer_bytes,info_sha256=obj.info_sha256))


def skeleton():
    with urlopen(SWC,timeout=90) as f:
        raw=f.read()
    if sha256(raw).hexdigest()!=SWC_SHA:
        raise ValueError(('CT1 skeleton changed',sha256(raw).hexdigest(),len(raw)))
    x=np.loadtxt(BytesIO(raw),usecols=(0,2,3,4,6))
    ids=x[:,0].astype(int)
    p=x[:,-1].astype(int)
    use=p>=0
    par=np.full(len(ids),-1,dtype=np.int64)
    par[use]=np.searchsorted(ids,p[use])
    if (np.any(np.diff(ids)<=0) or not np.isfinite(x).all() or
            np.any(par>=np.arange(len(ids))) or not np.array_equal(ids[par[use]],p[use])):
        raise ValueError('need the published parent-first CT1 forest')
    print('VALIDATED','SWC',len(ids),np.sum(~use),flush=True)
    return par,x[:,1:4]


def project(par,xyz,pts):
    """Exact nearest segments. Bound by vertex distance and half lengths.

    For each length group every segment closer than the current best
    must have its midpoint in a ball of radius best + max(length)/2.
    Sort ties by original child id as in the scalar segment scan.
    """
    child=np.flatnonzero(par>=0)
    start=xyz[par[child]]
    v=xyz[child]-start
    length2=np.einsum('ij,ij->i',v,v)
    length=np.sqrt(length2)
    # An initial bound uses exclusively vertices incident to a segment.
    end=np.unique(np.r_[child,par[child]])
    d=cKDTree(xyz[end]).query(pts)[0]
    best2=np.full(len(pts),np.inf)
    edge=np.full(len(pts),len(child),dtype=np.int64)
    alpha=np.zeros(len(pts))
    # Sorting by exponent limits spatial overfetch without truncating a path.
    group=np.frexp(length)[1]
    for exp in np.unique(group):
        pick=np.flatnonzero(group==exp)
        tree=cKDTree(start[pick]+v[pick]*.5)
        half=length[pick].max()*.5
        for low in range(0,len(pts),2048):
            high=min(len(pts),low+2048)
            radius=np.nextafter(d[low:high]+half,np.inf)
            ind=tree.query_ball_point(pts[low:high],radius)
            cnt=np.fromiter(map(len,ind),dtype=np.int64,count=high-low)
            if not cnt.sum():
                continue
            a=np.repeat(np.arange(low,high),cnt)
            b=pick[np.concatenate(ind).astype(np.intp)]
            residual=pts[a]-start[b]
            proj=np.einsum('ij,ij->i',residual,v[b])
            t=np.divide(proj,length2[b],out=np.zeros(len(b)),where=length2[b]>0).clip(0,1)
            residual-=t[:,None]*v[b]
            d2=np.einsum('ij,ij->i',residual,residual)
            rank=np.lexsort((b,d2,a))
            j=rank[np.r_[True,np.diff(a[rank])!=0]]
            keep=(d2[j]<best2[a[j]]) | ((d2[j]==best2[a[j]]) & (b[j]<edge[a[j]]))
            j=j[keep]
            best2[a[j]]=d2[j]
            edge[a[j]]=b[j]
            alpha[a[j]]=t[j]
    if not np.isfinite(best2).all():
        raise ValueError('unassigned projection')
    return child[edge],alpha,np.sqrt(best2)*UM_PER_VOXEL


def insert(par,xyz,child,t):
    """Subdivide each parent edge once at every projected contact."""
    n=len(par)
    destination=np.r_[np.arange(n),child]
    position=np.r_[np.ones(n),t]
    idx=np.arange(n+len(child))
    order=np.lexsort((idx,idx<n,position,destination))
    same=np.r_[False,np.diff(destination[order])==0]
    prev=par[destination[order]].copy()
    prev[same]=order[np.flatnonzero(same)-1]
    offset=position[order].copy()
    offset[same]-=position[prev[same]]
    length=np.linalg.norm(xyz-xyz[np.maximum(par,0)],axis=1)*UM_PER_VOXEL
    step=length[destination[order]]*offset
    step[prev<0]=0.
    parent=np.empty_like(prev)
    parent[order]=prev
    dist=np.empty_like(step)
    dist[order]=step
    if np.any(step<0.) or not np.allclose(np.bincount(destination,dist)[par>=0],length[par>=0]):
        raise ValueError('segment subdivision changed cable length')
    return parent,dist,order

@njit
def transfer(parent,dist,order,scale,n,src,post,ns,nt):
    """All source cells to every contact, no spatial cutoff.

    Post-order sums cover the node's own subtree. Pre-order adds the
    complement, removing the child's back-contribution first. A node
    with no connected input receives no evoked drive.
    """
    a=np.exp(-dist/scale)
    def pass_tree(b):
        for i in range(len(order)-1,-1,-1):
            c=order[i]
            p=parent[c]
            if p>=0:
                for j in range(b.shape[1]):
                    b[p,j]+=a[c]*b[c,j]
        for i in range(len(order)):
            c=order[i]
            p=parent[c]
            if p>=0:
                for j in range(b.shape[1]):
                    b[c,j]+=a[c]*(b[p,j]-a[c]*b[c,j])
    total=np.zeros((len(parent),1))
    for i in range(len(src)):
        total[n+i,0]=1.
    pass_tree(total)
    absolute=total[n+len(src):,0]
    if len(absolute)!=len(post):
        raise ValueError('mismatched output axis')
    # Use reciprocity, propagate each target's normalized readout back
    # through the same symmetric kernel. Scratch bounded by one block.
    result=np.zeros((nt,ns))
    batch=16
    scratch=np.empty((len(parent),batch))
    for lo in range(0,nt,batch):
        scratch.fill(0.)
        for i in range(len(post)):
            if lo<=post[i]<lo+batch and absolute[i]>0.:
                scratch[n+len(src)+i,post[i]-lo]=1./absolute[i]
        pass_tree(scratch)
        for i in range(len(src)):
            for j in range(min(batch,nt-lo)):
                result[lo+j,src[i]]+=scratch[n+i,j]
    return result,absolute.copy()


def incoming(edges,key,values):
    """Centroid of available coordinates at each post, weighted by counts."""
    total={}
    denom={}
    for x,y,n in edges:
        if x not in values or not key(x):
            continue
        total[y]=total.get(y,0.)+values[x]*n
        denom[y]=denom.get(y,0)+n
    return {y:total[y]/denom[y] for y in total}


def source_positions(anat,paths):
    eye=[(b,a,c) for b,(side,a,c) in anat.receptors.items() if side=='R']
    raw=np.array([r[1:] for r in eye],dtype=float)
    coords=np.stack([_angles_deg(raw,-1.,author_vertical=v)[:,1] for v in (False,True)],axis=1)
    r={b:x for (b,_,_),x in zip(eye,coords)}
    lamina=incoming(paths['l2']+paths['retina_to_l3'],lambda _:True,r)
    return incoming(paths['lamina_to_tm'],lambda _:True,lamina)


def structural(anat,paths,ids,tm,kernel):
    """Separate the implemented optical support from the assigned-column estimate."""
    registered=source_positions(anat,paths)
    src={b:np.array([float(x+y)]) for b,(side,x,y) in
         ((b,h) for b,h in anat.hexes.items() if h is not None) if side=='R'}
    full=[(x,y,n) for y in ids for x,e,n in anat.inputs(y)
          if anat.kind[x] in ('Tm1','Tm2','Tm4','Tm9') and anat.side[x]=='R']
    table={}
    for name,fields,routes in [('optical',registered,paths['tm_to_t5']),('assigned',src,full)]:
        center=incoming(routes,lambda x:anat.kind[x] in ('Tm1','Tm2','Tm4'),fields)
        trailing=incoming(routes,lambda x:anat.kind[x]=='Tm9',fields)
        dim=2 if name=='optical' else 1
        present=np.array([b in fields for b in tm],dtype=float)
        p=np.array([fields.get(b,np.zeros(dim)) for b in tm])
        w=kernel@present
        ct=kernel@p
        ct=np.divide(ct,w[:,None],out=np.full_like(ct,np.nan),where=w[:,None]>0)
        use=((w>0)&np.array([b in center and b in trailing for b in ids]))
        rows={'known_support':int(present.sum()),'usable_targets':int(use.sum())}
        total=kernel.sum(1)
        for bias,axis in enumerate(('legacy_deg','author_v_deg') if dim==2 else ('column_v',)):
            for t,sign in [('T5c',1),('T5d',-1)]:
                keep=[i for i,b in enumerate(ids) if use[i] and anat.kind[b]==t]
                if not keep:
                    continue
                dx=sign*np.array([ct[i,bias]-center[ids[i]][bias] for i in keep])
                dy=sign*np.array([center[ids[i]][bias]-trailing[ids[i]][bias] for i in keep])
                rows[axis+'_'+t]=dict(n=len(keep),ct1_expected=int(np.sum(dx>0)),
                    tm9_expected=int(np.sum(dy>0)),both=int(np.sum((dx>0)&(dy>0))),
                    ct1_median=float(np.median(dx)),tm9_median=float(np.median(dy)),
                    median_known_fraction=float(np.median(w[keep]/total[keep])))
        table[name]=rows
    return table


def direct_oracle(tree,n,aff,src,eff):
    """A mass check cannot detect a permutation. Verify the two established
    focal targets against direct geodesics, including every input body.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from .t5_path_anatomy import T5_BODIES
    parent,dist,_=tree
    kids=np.flatnonzero(parent>=0)
    tree_graph=csr_matrix((dist[kids],(kids,parent[kids])),shape=(len(parent),)*2)
    expected={}
    for target in T5_BODIES:
        where=np.flatnonzero(eff==target)
        if not len(where):
            raise ValueError('missing focal CT1 output')
        mass={k:np.zeros(src.max()+1) for k in CT1_LENGTHS_UM}
        for pos in where:
            d=dijkstra(tree_graph,directed=False,indices=n+len(aff)+pos)[n:n+len(aff)]
            for k in mass:
                w=np.exp(-d/k)
                if w.sum():
                    mass[k]+=np.bincount(src,w/w.sum(),minlength=len(mass[k]))
        expected[target]=mass
    return expected


def mapping(anat,paths,endpoints):
    ids=t5_inputs(anat,endpoints)
    par,xyz=skeleton()
    pts,aff,eff,shards=read_contacts(anat,ids)
    child,t,res=project(par,xyz,pts)
    tree=insert(par,xyz,child,t)
    tm,src=np.unique(aff,return_inverse=True)
    rank={b:i for i,b in enumerate(ids)}
    post=np.array([rank[b] for b in eff])
    counts=np.bincount(post,minlength=len(ids))
    quant=np.quantile(res,[.5,.95,1.]).tolist()
    print('VALIDATED','contacts',len(pts),'projection residual um',quant,flush=True)
    oracle=direct_oracle(tree,len(par),aff,src,eff)
    cases={}
    arrays={'tm':tm,'targets':ids,'contacts':counts}
    # Control: pool over the entire CT1 with equal gain per input contact.
    pooled=np.bincount(src)/len(src)
    arrays['pooled_fraction']=pooled
    variants={'pooled':counts[:,None]*pooled[None,:]}
    for scale in CT1_LENGTHS_UM:
        weight,mass=transfer(*tree,scale,len(par),src,post,len(tm),len(ids))
        connected=np.bincount(post[ mass>0. ],minlength=len(ids))
        expected=np.max(np.abs(weight.sum(1)-connected))
        print('VALIDATED',scale,'row residual',float(expected),'unconnected',int(np.sum(mass==0.)),flush=True)
        if (not np.isfinite(weight).all() or np.any(weight<0.)
                or not np.allclose(weight.sum(1),connected,atol=1e-10,rtol=1e-10)):
            raise ValueError('normalized contact mass')
        residual=max(float(np.max(np.abs(weight[rank[target]]-m[scale]))) for target,m in oracle.items())
        print('VALIDATED',scale,'direct geodesic max difference',residual,flush=True)
        if residual>1e-10:
            raise ValueError('CT1 focal transfer differs from direct geodesics')
        label='um'+str(int(scale))
        arrays[label]=weight
        variants[label]=weight
    for name,weight in variants.items():
        info=structural(anat,paths,ids,tm,weight)
        for key,r in info.items():
            print('MEASURE',name,key,json.dumps(r),flush=True)
        cases[name]=info
    return dict(graph=GRAPH_ID,skeleton_sha256=SWC_SHA,ct1=CT1,sources=len(tm),targets=len(ids),
                innervated=int(np.sum(counts>0)),input_contacts=len(aff),output_contacts=len(eff),
                projection_error_um_p50_p95_max=quant,origin=shards,registration=cases),arrays


def main(root,output):
    anat,_,paths,endpoints=published(root)
    report,arrays=mapping(anat,paths,endpoints)
    print('SUMMARY',json.dumps({k:v for k,v in report.items() if k not in ('origin','registration')}))
    output.mkdir(exist_ok=True)
    (output/'ct1.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'ct1.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        main(Path(folder),Path('vertical'))
