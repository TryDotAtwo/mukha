"""Measure a single fine segmentation section through each separating path."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
import json
import numpy as np
from scipy.ndimage import label,generate_binary_structure
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import tensorstore as ts
from .vertical_sites import SWC
from .ct1_vertical_map import insert,UM_PER_VOXEL
from .retinal_vertical import GRAPH_ID

ROOT='https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/'


def locate(b,sites,record):
    with urlopen(SWC+str(b)+'.swc?generation='+record['generation'],timeout=60) as src:
        blob=src.read()
    if sha256(blob).hexdigest()!=record['swc']:raise ValueError('SWC differs')
    swc=np.loadtxt(BytesIO(blob))
    idx={k:i for i,k in enumerate(swc[:,0].astype(int))}
    par=np.array([idx[p] if p>=0 else -1 for p in swc[:,-1].astype(int)])
    child,t,tag=(sites[str(b)+'_'+k] for k in ('child','t','tag'))
    parent,dist,order=insert(par,swc[:,2:5],child,t)
    xyzr=swc[:,2:6]
    xyzr=np.vstack([xyzr,xyzr[par[child]]*(1-t[:,None])+xyzr[child]*t[:,None]])
    points=np.arange(len(swc),len(parent))
    u=np.zeros(len(parent),int)
    v=np.zeros_like(u)
    u[points[tag=='TM']]=1
    v[points[tag!='TM']]=1
    nu,nv=int(u.sum()),int(v.sum())
    for x in order[::-1]:
        if parent[x]>=0:
            u[parent[x]]+=u[x]
            v[parent[x]]+=v[x]
    sel=np.flatnonzero((((u==nu)&(v==0))|((u==0)&(v==nv)))&(dist>0))
    if not len(sel):raise ValueError('no common separating interval')
    j=np.flatnonzero(parent>=0)
    g=csr_matrix((dist[j],(j,parent[j])),shape=(len(parent),len(parent)))
    arclength=dijkstra(g,indices=int(points[tag=='TM'][0]),directed=False)
    low=np.minimum(arclength[sel],arclength[parent[sel]])
    mid=low.min()+dist[sel].sum()/2
    edges=sel[(low<=mid)&(low+dist[sel]>=mid)]
    if not len(edges):raise ValueError('no separating midpoint')
    e=int(edges.min())
    i=parent[e]
    t=(mid-arclength[i])/(arclength[e]-arclength[i])
    pos=(1-t)*xyzr[i]+t*xyzr[e]
    direction=xyzr[e,:3]-xyzr[i,:3]
    return pos,direction/np.linalg.norm(direction)


def measure(a,b,point,unit,spacing):
    axis=int(np.argmax(abs(unit)))
    centre=np.rint(point[:3]).astype(int)
    radius=float(point[3])
    # Include the predicted section plus one coarse voxel diagonal.
    half=int(np.ceil(radius/abs(unit[axis])+np.linalg.norm(spacing)))
    halfspan=np.full(3,half,int)
    halfspan[axis]=0
    bounds=tuple(slice(int(c-r),int(c+r+1)) for c,r in zip(centre,halfspan))
    view=np.asarray(a[bounds+(0,)].read().result()).squeeze()
    hits=view==b
    segmentation,n=label(hits,structure=generate_binary_structure(2,1))
    counts=np.bincount(segmentation.ravel(),minlength=n+1)[1:]
    edge=np.unique(np.r_[segmentation[[0,-1]].ravel(),segmentation[:,[0,-1]].ravel()])
    clipped=bool(np.any(edge))
    # A circular straight cylinder cut at any obliquity contains a disk of
    # its radius in this plane. Erode the disk by half a pixel diagonal to
    # obtain a lower area bound from the union of voxel-centred squares.
    lower=float(np.pi*max(0.,radius-np.sqrt(.5))**2)
    q=dict(body=b,centre_vox=centre.tolist(),axis=axis,direction=unit.tolist(),
           sampled_shape=list(hits.shape),swc_radius_vox=radius,swc_radius_um=radius*UM_PER_VOXEL,
           all_label_pixels=int(hits.sum()),components=int(n),component_sizes=counts.tolist(),
           centre_hit=bool(hits[half,half]),clipped=clipped,minimum_disk_pixels=lower,
           excludes_centered_swc_cylinder=bool(hits.sum()<lower))
    if n==1 and not clipped:
        q['equivalent_radius_um_if_straight']=float(np.sqrt(hits.sum()*abs(unit[axis])/np.pi)*UM_PER_VOXEL)
    return q


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    sites=json.loads(Path('sites/sites.json').read_text())
    ports=json.loads(Path('ports/port.json').read_text())
    if sites['graph']!=GRAPH_ID or ports['graph']!=GRAPH_ID:raise ValueError('wrong reference')
    with urlopen(ROOT+'info',timeout=60) as r:
        meta=r.read()
        version=r.headers.get('x-goog-generation')
    info=json.loads(meta)
    scale,=[i for i,s in enumerate(info['scales'])
            if np.array_equal(s['resolution'],np.full(3,UM_PER_VOXEL*1000))]
    print('SCALE',scale,info['scales'][scale],flush=True)
    a=ts.open({'driver':'neuroglancer_precomputed','kvstore':ROOT,'scale_index':scale,
               'fill_missing_data_reads':False},open=True,read=True).result()
    print('VOLUME',a.domain,a.dtype,flush=True)
    if a.rank!=4 or a.dtype!=ts.uint64:raise ValueError('unexpected segmentation')
    result=dict(graph=GRAPH_ID,source=ROOT,generation=version,metadata_sha256=sha256(meta).hexdigest(),
                voxel_um=UM_PER_VOXEL,cells={})
    with np.load('sites/sites.npz',allow_pickle=False) as s:
        for k,record in sites['cells'].items():
            if not record['path'].get('separating_length_um',0):continue
            pos,unit=locate(int(k),s,record)
            ds,=ports['cells'][k]['quantization']['ds_intv']
            spacing=1+np.asarray(json.loads(ds))
            q=measure(a,int(k),pos,unit,spacing)
            print('SECTION',k,json.dumps(q),flush=True)
            result['cells'][k]=q
    (out/'sections.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
