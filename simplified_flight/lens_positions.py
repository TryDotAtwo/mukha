"""Join the direction of a registered column to the anatomical lens, if unique."""
from urllib.request import urlopen
from hashlib import sha1
from io import BytesIO
import numpy as np
from .column_rays import read_map


REVISION='99d2a43123db636cedb55af9ff31a59657e7d17e'
BLOB='78c05b5aac401cfd3d53893a98dd926aac637988'
SOURCE=f'https://raw.githubusercontent.com/reiserlab/eyemap_T4/{REVISION}/data/microCT/20240701.RData'


def lens_centres(folder=None,*,axis_field="ucl_rot_sm"):
    import rdata
    with urlopen(SOURCE,timeout=60) as req:
        blob=req.read()
    record=b'blob '+str(len(blob)).encode('ascii')+b'\x00'+blob
    if sha1(record,usedforsecurity=False).hexdigest()!=BLOB:
        raise ValueError('unexpected microCT')
    obj=rdata.read_rda(BytesIO(blob))
    lens=np.asarray(obj['lens'],float)
    match=np.asarray(obj['i_match']).ravel()
    left=np.asarray(obj['ind_left_lens'],bool).ravel()
    if axis_field not in ('ucl_rot','ucl_rot_sm'):raise ValueError('unknown microCT direction field')
    axis=np.asarray(obj[axis_field],float)
    if (axis.shape!=lens.shape or lens.shape!=(len(match),3) or left.shape!=match.shape
            or not np.array_equal(np.sort(match),np.arange(1,len(match)+1))
            or not (np.isfinite(axis).all() and np.isfinite(lens).all())):
        raise ValueError('missing lens or direction')
    # Author proc_eyemap.R orders cone vectors by their lens numbers.
    axis=axis[np.argsort(match)]
    keys=read_map(folder,normalized=False)
    pos={}
    stats={}
    for s,chosen in [('L',left),('R',~left)]:
        rays={k:v for k,v in keys.items() if k[0]==s}
        source=axis[chosen]
        xyz=lens[chosen]
        used=set()
        ambiguous=0
        distances=[]
        for key,ray in rays.items():
            # The published CSV has six decimals. No nearest-neighbour substitutions.
            error=np.max(np.abs(source-ray),axis=1)
            distances.append(error.min())
            hit=np.flatnonzero(error<=.5*10**-6)
            if len(hit)>1:ambiguous+=1
            if len(hit)==1:
                i=int(hit[0])
                if i in used:raise ValueError('duplicate lens in a hemisphere')
                used.add(i)
                pos[key]=xyz[i]/1000.  # micrometres to mm
        stats[s]=dict(lenses=len(source),columns=len(rays),unique=len(used),ambiguous=ambiguous,
                      worst_best_component_error=float(max(distances)),centroid_mm=(xyz.mean(axis=0)/1000.).tolist())
    return pos,stats
