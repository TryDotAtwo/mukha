"""Diagnose the registration join using the provider's own lens/medulla QC table."""
from hashlib import sha1
from io import BytesIO
from urllib.request import urlopen
from pathlib import Path
import json
import numpy as np
import rdata
from .column_rays import CATALOG,REVISION,read_map
from .lens_positions import SOURCE,BLOB

QC_URL=f'https://raw.githubusercontent.com/{CATALOG}/{REVISION}/maps/eyemap_mcns_f20240701/lens_med.rda'
QC_BLOB='ea40aff85e0ce87737d72c5014d3cf618fe5d88b'


def read(url,ref):
    with urlopen(url,timeout=60) as response:data=response.read()
    if sha1(b'blob '+str(len(data)).encode()+b'\x00'+data,usedforsecurity=False).hexdigest()!=ref:
        raise ValueError('wrong source')
    return rdata.read_rda(BytesIO(data))


def inspect(data,prefix):
    if isinstance(data,dict):
        for k,v in data.items():inspect(v,prefix+' '+k)
    elif isinstance(data,list):
        print('LIST',prefix,len(data))
        if len(data):inspect(data[0],prefix+'[0]')
    else:
        x=np.asarray(data)
        print('QC',prefix,type(data).__name__,x.shape,str(x.dtype),
              str(getattr(data,'columns',''))[:210],str(getattr(data,'dims',''))[:120],
              str(x[:2] if x.ndim else x)[:180])


def run():
    obj=read(SOURCE,BLOB)
    qc=read(QC_URL,QC_BLOB)
    inspect(qc,'binding')
    side=np.asarray(obj['ind_left_lens'],bool).ravel()
    order=np.argsort(np.asarray(obj['i_match']).ravel())
    rays=read_map(normalized=False)
    data={}
    for s,mask in [('L',side),('R',~side)]:
        rows=np.asarray([v for k,v in rays.items() if k[0]==s])
        # The archive distributes two different author directions.
        # Diagnose uniqueness and directional separation. No assignments from nearest.
        for key in ['ucl_rot','ucl_rot_sm']:
            vectors=np.asarray(obj[key])[order][mask]
            error=np.max(np.abs(rows[:,None,:]-vectors[None,:,:]),axis=2)
            indices=np.argmin(error,axis=1)
            rank=np.sort(error,axis=1)
            summary=data[s+'_'+key]=dict(n=len(rows),exact=int(np.sum((error<=.5e-6).sum(axis=1)==1)),
                 distinct_closest=len(np.unique(indices)),largest_deviation=float(rank[:,0].max()),
                 smallest_runner_up=float(rank[:,1].min()))
            print('ANGLES',s,key,summary)
    p=Path('vertical')
    p.mkdir(exist_ok=True)
    (p/'join.json').write_text(json.dumps(dict(qc=QC_URL,reference=QC_BLOB,angles=data),indent=2)+'\n')


if __name__=='__main__':run()
