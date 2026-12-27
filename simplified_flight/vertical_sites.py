"""Locate the LPi and Tm inputs to the T5 cells driving a measured sign reversal."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra,connected_components
from .retinal_vertical import GRAPH_ID,published
from .t5_ct1_contacts import Source,confident
from .ct1_vertical_map import UM_PER_VOXEL,project,insert
from .vs_visual_population import RELAY_TO_LAMINA

SWC='https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-swc/'
TM=tuple(RELAY_TO_LAMINA['T5'])
OUT={'T5c':('LPi34',),'T5d':('LPi43','VS')}
IN={'T5c':'LPi43','T5d':'LPi34'}


def choose(data,report):
    # A post-hoc influence set, never a population or parameter-fit cohort.
    # Only the primary 25 deg/cycle test. No selection on the other period.
    for period in ('25.0',):
        for key,row in report['summaries'][period].items():
            if key.split('_')[0] not in OUT or row['mean_gap']>=0:continue
            b=data[key+'_body']
            terms=data[key+'_'+period]
            excess=-terms.sum()
            neg=-terms[:,2]
            order=np.lexsort((b,-neg))
            order=order[neg[order]>0]
            acc=np.cumsum(neg[order])
            if not len(acc) or acc[-1]<excess:
                print('NOT_SUFFICIENT',key,period)
                continue
            last=int(np.searchsorted(acc,excess))
            # Keep all exact ties at the boundary.
            take=order[neg[order]>=neg[order[last]]]
            yield key,period,dict(bodies=b[take].tolist(),population=len(b),
                reversal=float(excess),selected_negative_cross=float(neg[take].sum()),
                before_last=float(acc[last-1]) if last else 0.)


def load_skeleton(b):
    with urlopen(SWC+str(b)+'.swc',timeout=60) as res:
        blob=res.read()
        gen=res.headers.get('x-goog-generation')
    data=np.loadtxt(BytesIO(blob))
    ids=data[:,0].astype(int)
    pos={k:i for i,k in enumerate(ids)}
    par=np.array([pos[p] if p>=0 else -1 for p in data[:,-1].astype(int)])
    if (data.shape[1]!=7 or len(pos)!=len(ids) or not np.isfinite(data).all()
            or np.any(par>=np.arange(len(ids)))):
        raise ValueError(('unexpected SWC ordering',b))
    return par,data[:,2:5],dict(swc=sha256(blob).hexdigest(),generation=gen,
        nodes=len(ids),roots=int((par<0).sum()),radius_source_range=[float(data[:,5].min()),float(data[:,5].max())])


def contacts(src,a,b,typ):
    aff={x:n for x,_,n in a.inputs(b) if a.kind[x] in (*TM,IN[typ])}
    eff={int(y):n for y,t in a.kind.items() if t in OUT[typ] for x,_,n in a.inputs(y) if x==b}
    def read(role,key,expected):
        records,ann=src.related(role,b)
        take=confident(records)&np.isin(records[key],list(expected))
        r=records[take]
        found=Counter(map(int,r[key]))
        if found!=Counter(expected):raise ValueError(('pair disagreement',b,role,found,expected))
        return r,ann[take]
    inp,ii=read('body_post','body_pre_u32',aff)
    out,oi=read('body_pre','body_post_u32',eff)
    partner=np.r_[inp['body_pre_u32'],out['body_post_u32']].astype(int)
    tag=np.array(['TM' if a.kind[x] in TM else 'LPi' for x in partner[:len(inp)]]+['out']*len(out))
    reg=src.legend('primary_roi')
    comp=src.legend('compartment_post')
    names=[str(reg.get(int(i),int(i))) for i in np.r_[inp['primary_roi'],out['primary_roi']]]
    detail={}
    for t in ('TM','LPi','out'):
        mask=tag==t
        detail[t]=dict(n=int(mask.sum()),roi=dict(Counter(np.array(names)[mask].tolist())),
                     partners=dict(Counter(a.kind[x] for x in partner[mask])))
        if t!='out':
            detail[t]['postsynaptic_compartment']=dict(Counter(str(comp.get(int(k),int(k)))
                for k in inp['compartment_post'][mask[:len(inp)]]))
    xyz=np.vstack([inp['post_xyz'],out['pre_xyz']]).astype(float)
    if not np.isfinite(xyz).all():raise ValueError('bad site location')
    return xyz,tag,partner,np.r_[ii,oi],detail


def span(par,dist,order,tag):
    # The sum of lengths of edges separating all Tm inputs on one side
    # from all returns and all outputs on the other is the distance between
    # the two minimal connected subtrees, when the sites share a component.
    n=len(par)-len(tag)
    ix=np.flatnonzero(par>=0)
    graph=csr_matrix((dist[ix],(ix,par[ix])),shape=(len(par),len(par)))
    _,component=connected_components(graph,directed=False)
    sites=np.arange(n,len(par))
    groups=component[sites]
    info=dict(site_components=int(len(set(groups.tolist()))))
    if not all((tag==k).any() for k in ('TM','LPi','out')):
        info.update(missing=[k for k in ('TM','LPi','out') if not (tag==k).any()])
        return info
    # Subdivision can create zero-length links, so work on the original
    # stored sparse edges with directed=False to retain coincident sites.
    d=dijkstra(graph,directed=False,indices=sites[tag=='out'])[:,sites]
    for k in ('TM','LPi'):
        paths=d[:,tag==k]
        finite=paths[np.isfinite(paths)]
        info[k]=dict(pairs=int(paths.size),connected=int(finite.size),
            distance_um=np.percentile(finite,[0,50,100]).tolist() if len(finite) else None)
    if info['site_components']!=1:return info
    i=np.zeros(len(par),int)
    j=np.zeros_like(i)
    i[sites[tag=='TM']]=1
    j[sites[tag!='TM']]=1
    ni,nj=i.sum(),j.sum()
    for x in order[::-1]:
        p=par[x]
        if p>=0:
            i[p]+=i[x]
            j[p]+=j[x]
    sep=((i==ni)&(j==0))|((i==0)&(j==nj))
    info['separating_length_um']=float(dist[sep].sum())
    return info


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    report=json.loads(Path('power/power.json').read_text())
    if report['graph']!=GRAPH_ID:raise ValueError('wrong graph')
    with np.load('power/power.npz',allow_pickle=False) as z:
        selected={k+'_'+p:v for k,p,v in choose(z,report)}
    print('INFLUENCE',selected,flush=True)
    roots=Path('resources')
    roots.mkdir(exist_ok=True)
    a,_,_,_=published(roots)
    data={}
    evidence=dict(graph=GRAPH_ID,selection=selected,cells={})
    src=Source()
    for k,row in selected.items():
        for b in row['bodies']:
            kind=a.kind[b]
            if kind+'_'+a.side[b]!=k.rsplit('_',1)[0]:raise ValueError(('site identity',k,b))
            par,xyz,meta=load_skeleton(b)
            points,tag,partner,ann,detail=contacts(src,a,b,kind)
            child,t,error=project(par,xyz,points)
            parent,dist,order=insert(par,xyz,child,t)
            summary=span(parent,dist,order,tag)
            q=evidence['cells'][str(b)]=dict(kind=kind,side=a.side[b],**meta,contacts=detail,
                projection_error_um=np.percentile(error,[0,50,100]).tolist(),path=summary)
            print('SITES',b,kind,json.dumps(q),flush=True)
            for name,x in dict(child=child,t=t,error_um=error,tag=tag,partner=partner,annotation=ann).items():
                data[str(b)+'_'+name]=x
    evidence.update(info=src.info_sha256,generations={k:v['generation'] for k,v in src.shards.items()},
                    source_bytes=src.transfer_bytes)
    np.savez_compressed(out/'sites.npz',**data)
    (out/'sites.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
