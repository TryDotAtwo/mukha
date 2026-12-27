"""Axial conductance bounds from the actual local label, conditional on two open end faces."""
from urllib.request import urlopen
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
from scipy.ndimage import label,generate_binary_structure
import tensorstore as ts
from .vertical_sections import ROOT
from .retinal_vertical import GRAPH_ID


def slab(volume,b,section,step):
    axis=section['axis']
    center=np.array(section['centre_vox'])
    n=int(step[axis])  # exact spacing declared by the SWC generator
    if n%2 or n<=0:raise ValueError('need a symmetric axial interval')
    half=np.full(3,(section['sampled_shape'][0]-1)//2,int)
    half[axis]=n//2
    bounds=tuple(slice(int(c-r),int(c+r+1)) for c,r in zip(center,half))
    view=np.moveaxis(np.asarray(volume[bounds+(0,)].read().result()),axis,0)
    mask=view==b
    del view
    if int(mask[n//2].sum())!=section['all_label_pixels']:
        raise ValueError(('midplane changed',b))
    labels,count=label(mask,structure=generate_binary_structure(3,1))
    both=np.intersect1d(labels[0],labels[-1])
    both=both[both!=0]
    subset=np.isin(labels,both)
    clipped=bool(subset[:,[0,-1],:].any() or subset[:,:,[0,-1]].any())
    lateral=bool(mask[:,[0,-1],:].any() or mask[:,:,[0,-1]].any())
    cos=abs(section['direction'][axis])
    baseline=np.pi*section['swc_radius_vox']**2*cos/n
    q=dict(axis=axis,steps=n,window=list(mask.shape),body=b,
           components=int(count),through_components=len(both),
           lateral_label=lateral,through_clipped=clipped,swc_cylinder=baseline)
    if not len(both):
        q.update(status='no component joins the two faces')
        return q
    crossings=np.sum(subset[1:]&subset[:-1],axis=(1,2))
    if not np.all(crossings>0):raise ArithmeticError('missing cut in through component')
    upper=1/sum(Fraction(1,int(k)) for k in crossings)
    straight=int(subset.all(axis=0).sum())
    lower=Fraction(straight,n)
    if lower>upper:raise ArithmeticError('inconsistent flux and cut certificates')
    q.update(plane_crossings=crossings.tolist(),straight_columns=straight,
             upper=float(upper),lower=float(lower),upper_over_swc=float(upper/baseline),
             lower_over_swc=float(lower/baseline))
    if clipped or len(both)>1 or lateral:
        q.update(status='cropped slab only, anatomical attribution unresolved')
    elif upper<baseline:
        q.update(status='below SWC cylinder')
    elif lower>baseline:
        q.update(status='above 1D cable estimate')
    else:q.update(status='bounds overlap')
    return q


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    sec=json.loads(Path('sections/sections.json').read_text())
    ports=json.loads(Path('ports/port.json').read_text())
    if any(x['graph']!=GRAPH_ID for x in (sec,ports)):raise ValueError('incompatible graph')
    with urlopen(ROOT+'info',timeout=60) as src:
        raw=src.read()
    if sha256(raw).hexdigest()!=sec['metadata_sha256']:raise ValueError('changed volume')
    specs=json.loads(raw)
    level,=[i for i,q in enumerate(specs['scales'])
            if np.array_equal(q['resolution'],np.full(3,sec['voxel_um']*1000))]
    a=ts.open({'driver':'neuroglancer_precomputed','kvstore':ROOT,'scale_index':level,
               'fill_missing_data_reads':False},open=True,read=True).result()
    result=dict(graph=GRAPH_ID,voxel_um=sec['voxel_um'],units='G rho / h',cells={})
    for k,s in sec['cells'].items():
        ds,=ports['cells'][k]['quantization']['ds_intv']
        q=slab(a,int(k),s,1+np.asarray(json.loads(ds)))
        result['cells'][k]=q
        print('SLAB',k,json.dumps({x:y for x,y in q.items() if x!='plane_crossings'}),flush=True)
    (out/'slab.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
