"""Complete a T5 voltage row only when the named contact reconstruction failed."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json
from collections import Counter
import numpy as np

from .thermal_escape_replay import A,REST,DELAY,DT_MS
from .graded_equilibrium import tangent
from .vertical_frequency import responses
from .vertical_sites import load_skeleton,project
from .vertical_ports import geometry,transfer
from .t5_ct1_contacts import Source,confident
from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry
from .live_signed_point import Topology
from .relay_operating import traces


def complete(b,cell,held,a,top,s,state,report,op):
    d,w,p,r=op
    i=a.lookup[b]
    partners={}
    for role,(x,y,n,_) in zip(top.roles,top.operators,strict=True):
        mask=y==i
        for j,k in zip(x[mask],n[mask],strict=True):
            key=int(a.ids[j])
            if key in partners:raise ValueError('duplicate owner')
            partners[key]=(role,int(k))
    before=Counter(map(int,s[str(b)+'_partner'][s[str(b)+'_tag']!='out']))
    if any(key not in partners or partners[key][1]!=n for key,n in before.items()):
        raise ValueError('incompatible previous contact set')
    missing={k:state for k,state in partners.items() if k not in before}
    print('ADDITIONAL',b,[(k,a.kind[k],v) for k,v in missing.items()],flush=True)
    child,t,tag,partner=(s[str(b)+'_'+k] for k in ('child','t','tag','partner'))
    provenance={}
    if missing:
        reader=Source()
        rec,ids=reader.related('body_post',b)
        use=confident(rec)&np.isin(rec['body_pre_u32'],list(missing))
        pre=rec['body_pre_u32'][use]
        if not Counter(map(int,pre))==Counter({k:x[1] for k,x in missing.items()}):
            raise ValueError('unmatched additional contacts')
        par,xyz,meta=load_skeleton(b)
        if meta['swc']!=cell['swc']:raise ValueError('different morphology')
        h,alpha,error=project(par,xyz,rec['post_xyz'][use].astype(float))
        child,t=np.r_[child,h],np.r_[t,alpha]
        tag=np.concatenate([tag,np.array([missing[int(k)][0] for k in pre])])
        partner=np.r_[partner,pre]
        provenance=dict(annotations=ids[use].tolist(),error_um=error.tolist(),
                        additional_sources=[dict(body=k,family=a.kind[k],role=role,n=n)
                                        for k,(role,n) in missing.items()])
    site,cap,lap,_,_=geometry(b,cell,child,t)
    take=tag!='out'
    pre=partner[take]
    index=np.array([a.lookup[int(x)] for x in pre])
    wave={int(k):v for k,v in zip(state['body_ids'],state['intact_voltage'],strict=True)}
    scale={int(k):v for k,v in zip(state['body_ids'],state['intact_numerical_scale'],strict=True)}
    unknown=sorted(set(map(int,pre))-wave.keys())
    z=np.exp(2j*np.pi*report['frequency_hz']*DT_MS/1000)
    f=z**(-DELAY)*(1-p)*(1-r)/((1-p/z)*(1-r/z))
    if unknown:
        # Only new source rows and their unrecorded ancestors are solved.
        # Existing observations are fixed boundaries with pre-release phase A/z.
        clamp=np.array([a.lookup[int(k)] for k in state['receptor_ids']])
        elev=state['elev_deg']
        cols=[np.ones(len(clamp))]
        for period in report['periods_deg']:
            u=np.exp((-2j*np.pi/period)*elev)
            cols.extend([u,u.conjugate()])
        known=np.array([a.lookup[int(k)] for k in state['body_ids']])
        boundary=np.r_[clamp,known]
        drive=np.vstack([np.stack(cols,axis=1),state['intact_voltage']*(A/z)])
        obs=np.array([a.lookup[k] for k in unknown])
        v,e,solver=responses(w,d,f,z,boundary,drive,obs)
        wave.update(zip(unknown,v,strict=True))
        scale.update(zip(unknown,e,strict=True))
        provenance.update(completed=unknown,solve=solver)
    if not set(w.getrow(i).indices)<=set(index):raise ValueError('unassigned source')
    weights=w.getrow(i).toarray().ravel()[index]/np.array([partners[int(j)][1] for j in pre])
    coef=weights*(f/(z-d[i]))
    inputs=np.stack([wave[int(k)] for k in pre])
    loc,stats=transfer(cap,lap,site,tag,d[i],z)
    point=coef@inputs
    terminal=(coef*loc[take])@inputs
    bound=abs(coef)@np.stack([scale[int(k)] for k in pre])+scale[b]
    discrepancy=abs(point-wave[b])
    direct=tag[take]!='LPi'
    gap={}
    for j,period in enumerate(report['periods_deg']):
        m,n=np.array([1,2])+2*j
        if report['preferred'][cell['kind']]<0:m,n=n,m
        gap[str(period)]={k:float(abs(v[m])-abs(v[n])) for k,v in
              [('recorded',wave[b]),('reconstructed',point),('terminal',terminal),
               ('direct',(coef*direct)@inputs),('direct_terminal',(coef*direct*loc[take])@inputs)]}
    stats.update(compatible=bool((discrepancy<=bound).all()),kind=cell['kind'],
        point_closure=float(discrepancy.max()),reference_error_scale=float(bound.max()),
        prior_error=held['point_closure'],comparisons=gap,**provenance)
    print('COMPLETE_ROW',b,json.dumps(stats,allow_nan=False),flush=True)
    return stats,dict(child=child,t=t,tag=tag,partner=partner,port_ratio=loc,coef=coef,
        point=point,terminal=terminal,closure=discrepancy,reference_scale=bound,source_wave=inputs)


def run():
    dirs=Path('resources'),Path('vertical')
    for d in dirs:d.mkdir(exist_ok=True)
    root,out=dirs
    cells=json.loads(Path('sites/sites.json').read_text())
    previous=json.loads(Path('ports/port.json').read_text())
    with ZipFile('input.zip') as raw:
        meta=json.loads(raw.read('vertical-frequency/frequency.json'))
        with np.load(BytesIO(raw.read('vertical-frequency/frequency.npz')),allow_pickle=False) as f:
            data=dict(f)
    if not all(doc['graph']==GRAPH_ID for doc in (cells,previous,meta)):
        raise ValueError('mismatched reference')
    a,vision,paths,_=published(root)
    _,labels,_=chemistry(a,root)
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    top=Topology(a,paths,vision,labels,on_path='relay',
                 relay_offsets_mv={k:x[0]-REST for k,x in tr.items()},vertical='bilateral')
    op=tangent(top)
    changed={}
    variables={}
    with np.load('sites/sites.npz',allow_pickle=False) as s:
        for k,held in previous['cells'].items():
            if held['compatible']:continue
            stats,arr=complete(int(k),cells['cells'][k],held,a,top,s,data,meta,op)
            changed[k]=stats
            variables.update({k+'_'+q:y for q,y in arr.items()})
    np.savez_compressed(out/'completed.npz',**variables)
    (out/'completed.json').write_text(json.dumps(dict(graph=GRAPH_ID,recomputed=changed),
                                          indent=2,allow_nan=False)+'\n')
    if not all(v['compatible'] for v in changed.values()):raise ArithmeticError('row still open')


if __name__=='__main__':run()
