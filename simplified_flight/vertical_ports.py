"""Passive spatial sensitivity of the recorded T5 terminal readout, fixed presynaptic waves."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
from hashlib import sha256
import json

import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from .ct1_vertical_map import insert,UM_PER_VOXEL
from .vertical_sites import SWC
from .thermal_escape_replay import DT_MS,DELAY,REST,A,TAU_M_MS
from .retinal_vertical import PARAMETERS,GRAPH_ID
from .t5_vs_opponency import ACH_REVERSAL_MV,GLUCL_MAX_RATE_PER_CONTACT_MS,GLUCL_REVERSAL_MV

# Passive part of the T5 Fig.5 simulation by Vieira, Deistler et al.
# These values define a conditional cable, not measured MaleCNS parameters.
RA_OHM_CM=250.
RM_OHM_CM2=20_000.
CM_UF_CM2=1.


def geometry(b,meta,child,t):
    with urlopen(SWC+str(b)+'.swc?generation='+meta['generation'],timeout=60) as src:
        blob=src.read()
    if sha256(blob).hexdigest()!=meta['swc']:raise ValueError('skeleton changed')
    swc=np.loadtxt(BytesIO(blob))
    import re
    header=' '.join(x.decode('ascii',errors='replace') for x in blob.splitlines() if x.startswith(b'#'))
    step=re.findall(r'ds_intv[^\[]*(\[[0-9, ]+\])',header)
    levels,cnt=np.unique(swc[:,5],return_counts=True)
    quantization=dict(ds_intv=step,radius_values=levels.tolist(),counts=cnt.tolist())
    print('RESOLUTION',b,step,len(levels),levels[:5],cnt[:5],flush=True)
    pos={k:i for i,k in enumerate(swc[:,0].astype(int))}
    par=np.array([pos[p] if p>=0 else -1 for p in swc[:,-1].astype(int)])
    parent,dist,order=insert(par,swc[:,2:5],child,t)
    r=swc[:,5]*UM_PER_VOXEL
    if not np.all(r>0):raise ValueError('no radius model')
    radius=np.r_[r,(1-t)*r[par[child]]+t*r[child]]
    # Contacts projected to exactly the same cross section share a node.
    rep=np.arange(len(parent))
    for x in order:
        if parent[x]>=0 and dist[x]==0:
            rep[x]=rep[parent[x]]
    free,index=np.unique(rep,return_inverse=True)
    j=np.flatnonzero(dist>0)
    k=parent[j]
    x,y=index[j],index[k]
    if len(j)+1!=len(free) or (x==y).any():raise ValueError('single connected tree required')
    a,c=radius[j],radius[k]
    # Integrate 1/axial cross-section along each linear taper.
    axial=1e5*np.pi*a*c/(RA_OHM_CM*dist[j])  # nS
    # Frustum lateral area (no artificial end disks). Split at the midpoint.
    slant=np.hypot(dist[j],a-c)
    area=np.bincount(x,np.pi*slant*(3*a+c)/4,minlength=len(free))
    area+=np.bincount(y,np.pi*slant*(a+3*c)/4,minlength=len(free))
    cap=.01*area*CM_UF_CM2                   # pF
    lap=coo_matrix((np.r_[axial,axial,-axial,-axial],
                   (np.r_[x,y,x,y],np.r_[x,y,y,x])),shape=(len(free),len(free))).tocsc()
    return index[len(par):],cap,lap,r,quantization


def phasic(tags,meta):
    # Reconstruct a *single* target row of the saved tangent. The only assumed
    # sources here are named Tm and LPi. Other inputs, if present, must show
    # up in the point closure discrepancy, never be fitted away.
    tm=tags=='TM'
    if not (tm|(tags=='LPi')).all():raise ValueError('unknown drive')
    rate=np.where(tm,PARAMETERS['max_rate_per_contact_ms'],GLUCL_MAX_RATE_PER_CONTACT_MS)
    reversal=np.where(tm,ACH_REVERSAL_MV,GLUCL_REVERSAL_MV)
    g=.5*rate.sum()
    mean=(.5*rate@(reversal-REST))/g
    atten=np.exp(-DT_MS*g)
    effect=(-np.expm1(-DT_MS*g)/g)*(reversal-REST-mean)+DT_MS*atten*mean
    w=A*effect*rate/(4*PARAMETERS['rise_mv'])
    z=np.exp(2j*np.pi*meta['frequency_hz']*DT_MS/1000)
    p,r=(np.exp(-DT_MS/PARAMETERS[k]) for k in ('release_tau_ms','receptor_tau_ms'))
    f=z**(-DELAY)*(1-p)*(1-r)/((1-p/z)*(1-r/z))
    return w,A*atten,z,f



def transfer(cap,lap,site,tags,d,z):
    # A single reciprocal solve gives each input's coupling to the mean
    # output site under equal presynaptic contact observation. The backward
    # Euler axial step R conserves charge. Solve (z R^-1 - d I)u = input.
    out=site[tags=='out']
    weights=np.bincount(out,minlength=len(cap))/len(out)
    L=diags((z-d)*cap,format='csc')+z*DT_MS*lap
    lu=splu(L)
    probe=lu.solve(weights.astype(complex))
    ratio=probe*(z-d)*cap.sum()
    # Compare with the exact spatial common mode and with the point limit.
    common=ratio@(cap/cap.sum())
    residual=float(np.max(abs(L@probe-weights)))
    response=ratio[site]
    summary={}
    for tag in ('TM','LPi'):
        h=response[tags==tag]
        summary[tag]=dict(magnitude=np.percentile(abs(h),[0,50,100]).tolist(),
                     phase_deg=np.percentile(np.angle(h,deg=True),[0,50,100]).tolist(),
                     mean_real=float(h.real.mean()),mean_imag=float(h.imag.mean()))
    summary.update(common_mode_error=float(abs(common-1)),residual=residual,capacitance_pF=float(cap.sum()))
    return response,summary


def solve(b,cell,s,meta,zdata,lookup):
    child,t,tag,partner=(s[str(b)+'_'+k] for k in ('child','t','tag','partner'))
    site,cap,lap,r,quantization=geometry(b,cell,child,t)
    take=tag!='out'
    sources=np.array([lookup[int(x)] for x in partner[take]])
    target=lookup[b]
    amplitude=zdata['intact_voltage']
    error=zdata['intact_numerical_scale']
    w,d,z,f=phasic(tag[take],meta)
    location,row=transfer(cap,lap,site,tag,d,z)
    inputs=amplitude[sources]
    coef=w*(f/(z-d))
    point=coef@inputs
    err=abs(point-amplitude[target])
    saved_scale=abs(coef)@error[sources]+error[target]
    row.update(quantization=quantization,point_closure=float(err.max()),reference_error_scale=float(saved_scale.max()),
               compatible=bool((err<=saved_scale).all()),radius_um=np.percentile(r,[0,50,100]).tolist(),
               kind=cell['kind'],comparisons={})
    cable=(coef*location[take])@inputs
    direct=(tag[take]=='TM')
    layer=(coef*direct)@inputs
    shifted=(coef*location[take]*direct)@inputs
    for j,period in enumerate(meta['periods_deg']):
        p,n=np.array([1,2])+2*j
        if meta['preferred'][cell['kind']]<0:p,n=n,p
        row['comparisons'][str(period)]={k:float(abs(v[p])-abs(v[n])) for k,v in
             [('recorded',amplitude[target]),('reconstructed',point),('terminal',cable),
              ('tm_named',layer),('tm_terminal',shifted)]}
    return row,dict(port_ratio=location,source=partner,tag=tag,point=point,terminal=cable,
                 point_direct=layer,terminal_direct=shifted,closure=err,reference_scale=saved_scale)



def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    file=Path('sites')
    record=json.loads((file/'sites.json').read_text())
    with ZipFile('input.zip') as raw:
        meta=json.loads(raw.read('vertical-frequency/frequency.json'))
        with np.load(BytesIO(raw.read('vertical-frequency/frequency.npz')),allow_pickle=False) as a:
            data=dict(a)
    if (meta['graph']!=GRAPH_ID or record['graph']!=GRAPH_ID or
            meta['delay_ticks']!=DELAY or meta['dt_ms']!=DT_MS or
            RM_OHM_CM2*CM_UF_CM2/1000!=TAU_M_MS):
        raise ValueError('wrong topology or clock')
    lookup={int(b):j for j,b in enumerate(data['body_ids'])}
    result=dict(graph=GRAPH_ID,RA_ohm_cm=RA_OHM_CM,RM_ohm_cm2=RM_OHM_CM2,CM_uF_cm2=CM_UF_CM2,
            radius_assumption='SWC radius in same units as coordinates, 8 nm per unit',
            frozen_sources=True,uniform_tonic_load=True,measured_passive_params=False,
            biological_acceptance=False,cells={})
    arrays={}
    with np.load(file/'sites.npz',allow_pickle=False) as s:
        for k,cell in record['cells'].items():
            row,state=solve(int(k),cell,s,meta,data,lookup)
            print('CABLE',k,json.dumps(row,allow_nan=False),flush=True)
            result['cells'][k]=row
            arrays.update({k+'_'+name:x for name,x in state.items()})
    np.savez_compressed(out/'port.npz',**arrays)
    (out/'port.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
