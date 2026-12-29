"""Reconstruct the two APL contact projections from the public neuron shards.

The old binary mapping is not a dependency. Preserve every directed CSR
contact and the index of both endpoints of self/inter-APL contacts.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from numba import njit

from remote_work.hige_order_20261106.male_cns_artificial_profile_20261122 import SWC


def skeleton(body):
    count,digest=SWC[body]
    url=('https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/'
         f'skeletons-malecns/skeletons-swc/{body}.swc')
    with urlopen(url,timeout=60) as r:
        data=r.read()
    if sha256(data).hexdigest()!=digest:raise ValueError(('skeleton changed',body,len(data)))
    swc=np.loadtxt(BytesIO(data),ndmin=2)
    if swc.shape!=(count,7) or not np.isfinite(swc).all():raise ValueError('invalid skeleton')
    order={int(v):i for i,v in enumerate(swc[:,0])}
    if len(order)!=len(swc):raise ValueError('duplicate skeleton node')
    parent=np.array([-1 if j<0 else order[int(j)] for j in swc[:,6]],np.int64)
    return parent,swc[:,2:5].copy(),swc[:,5].copy()


def bounds_tree(parent,xyz):
    # Median partition by longest spatial span. Single-segment leaves.
    child=np.flatnonzero(parent>=0)
    start=xyz[parent[child]]
    end=xyz[child]
    centers=(start+end)/2
    low=np.minimum(start,end)
    high=np.maximum(start,end)
    size=2*len(child)-1
    lo=np.empty((size,3));hi=np.empty_like(lo)
    link=np.empty((size,2),np.int64)
    def split(i,ids):
        if len(ids)==1:
            j=ids[0]
            lo[i]=low[j];hi[i]=high[j]
            link[i]=(-1,child[j])
            return
        here=centers[ids]
        dim=np.argmax(np.ptp(here,axis=0))
        mid=len(ids)//2
        ids=ids[np.argpartition(here[:,dim],mid)]
        left,right=i+1,i+2*mid
        split(left,ids[:mid])
        split(right,ids[mid:])
        lo[i]=np.minimum(lo[left],lo[right])
        hi[i]=np.maximum(hi[left],hi[right])
        link[i]=(left,right)
    split(0,np.arange(len(child)))
    return lo,hi,link


@njit
def distance_box(p,lower,upper):
    total=0.
    for i in range(3):
        v=max(0.,lower[i]-p[i],p[i]-upper[i])
        total+=v*v
    return total


@njit
def project(coords,parent,xyz,lo,hi,link):
    children=np.empty(len(coords),np.int64)
    fractions=np.empty(len(coords))
    dist=np.empty(len(coords))
    stack=np.empty(len(link),np.int64)
    for i,p in enumerate(coords):
        best=np.inf
        child=-1
        fraction=0.
        stack[0]=0
        size=1
        while size:
            size-=1
            j=stack[size]
            if distance_box(p,lo[j],hi[j])>best:continue
            left,right=link[j]
            if left>=0:
                if distance_box(p,lo[left],hi[left])<distance_box(p,lo[right],hi[right]):
                    left,right=right,left
                stack[size]=left;stack[size+1]=right
                size+=2
                continue
            x=xyz[parent[right]]
            y=xyz[right]
            numer=denom=0.
            for k in range(3):
                delta=y[k]-x[k]
                numer+=(p[k]-x[k])*delta
                denom+=delta*delta
            u=min(1.,max(0.,numer/denom))
            dsq=0.
            for k in range(3):
                d=p[k]-(x[k]+u*(y[k]-x[k]))
                dsq+=d*d
            if dsq<best or (dsq==best and right<child):
                child=right
                fraction=u
                best=dsq
        children[i]=child
        fractions[i]=fraction
        dist[i]=np.sqrt(best)
    return children,fractions,dist


def main():
    from .retinal_vertical import GRAPH_ID,published
    from .t5_ct1_contacts import Source,confident
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,_,_=published(root)
    bodies=sorted(b for b,k in a.kind.items() if k=='APL')
    if bodies!=sorted(SWC):raise ValueError(('APL identities',bodies))
    index=np.array([a.lookup[b] for b in bodies],np.int64)
    isapl=np.isin(a.src,index)
    for j in index:isapl[a.ptr[j]:a.ptr[j+1]]=True
    e=np.flatnonzero(isapl)
    pre=a.src[e].astype(np.int64)
    post=np.searchsorted(a.ptr,e,side='right')-1
    count=a.weights[e].astype(np.int64)
    z=dict(edge_id=e,edge_pre=pre,edge_post=post,edge_count=count,apl_body_ids=np.array(bodies),
           apl_graph_indices=index)
    lut={(int(a.ids[x]),int(a.ids[y])):i for i,(x,y) in enumerate(zip(pre,post,strict=True))}
    if len(lut)!=len(e):raise ValueError('duplicate CSR pair')
    meta=dict(graph=GRAPH_ID,pairs=len(e),contacts=int(count.sum()),projections={})
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    identifiers=[]
    pairs=[]
    for body in bodies:
        parent,xyz,radius=skeleton(body)
        print('SWC',body,len(parent),sum(parent<0),xyz.min(0),xyz.max(0),np.median(radius),flush=True)
        tree=bounds_tree(parent,xyz)
        for side in ('pre','post'):
            # Each relation is a separate read of one body, under the source
            # reader's existing per-request size and decompression limits.
            source=Source()
            raw,ids=source.related('body_'+side,body)
            mask=confident(raw)
            rec=raw[mask];ann=ids[mask]
            row=np.array([lut.get((int(x),int(y)),-1)
                          for x,y in zip(rec['body_pre_u32'],rec['body_post_u32'],strict=True)])
            eligible=row>=0
            rec=rec[eligible];ann=ann[eligible];row=row[eligible]
            expected=np.where((pre if side=='pre' else post)==a.lookup[body],count,0)
            observed=np.bincount(row,minlength=len(e))
            if not np.array_equal(observed,expected):
                j=int(np.flatnonzero(observed!=expected)[0])
                raise ValueError(('CSR count',body,side,int(e[j]),int(observed[j]),int(expected[j])))
            p=rec[side+'_xyz'].astype(np.float64)
            if not np.isfinite(p).all():raise ValueError('nonfinite location')
            child,frac,dist=project(p,parent,xyz,*tree)
            if np.any(child<0) or not np.isfinite(dist).all():raise ValueError('invalid projection')
            name=f'{body}_{side}'
            z[name+'_ids']=ann
            z[name+'_child']=child
            z[name+'_fraction']=frac
            z[name+'_distance_vox']=dist
            identifiers.append(ann)
            pairs.append(row)
            extrema=[float(np.min(dist)),float(np.median(dist)),float(np.max(dist))]
            meta['projections'][name]=dict(n=len(p),roots=int(sum(parent<0)),min_median_max_vox=extrema,
                      raw=len(raw),thresholded=len(ids)-int(mask.sum()),outside=int((~eligible).sum()),
                      swc=SWC[body][1],shards=source.shards,source_bytes=source.transfer_bytes,
                      info=source.info_sha256,requests=source.requests)
            print('PROJECT',body,side,len(raw),len(p),extrema,source.transfer_bytes,flush=True)
    # Merge the two endpoints of recurrent records by publisher annotation ID.
    ann=np.concatenate(identifiers)
    slot=np.concatenate(pairs)
    unique,first,inv=np.unique(ann,return_index=True,return_inverse=True)
    inv=inv.reshape(-1)
    if not np.array_equal(slot[first][inv],slot):raise ValueError('same annotation on different pairs')
    by_id=slot[first]
    if not np.array_equal(np.bincount(by_id,minlength=len(e)),count):
        raise ValueError('annotation IDs disagree across directions')
    z['annotation_ids']=unique
    z['source_row']=np.arange(len(unique),dtype=np.int64)
    z['source_pre']=pre[by_id];z['source_post']=post[by_id];z['contact_edge']=e[by_id]
    for name in meta['projections']:
        z[name+'_source_row']=np.searchsorted(unique,z.pop(name+'_ids'))
    both=np.isin(pre,index)&np.isin(post,index)
    meta['internal']={f'{a.ids[pre[j]]}->{a.ids[post[j]]}':int(count[j]) for j in np.flatnonzero(both)}
    np.savez_compressed(out/'apl.npz',**z)
    meta['mapping_sha256']=sha256((out/'apl.npz').read_bytes()).hexdigest()
    (out/'apl.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('APL_BOUNDARY',len(e),len(unique),meta['internal'],meta['mapping_sha256'])


if __name__=='__main__':main()
