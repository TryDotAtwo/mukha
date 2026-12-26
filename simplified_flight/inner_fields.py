"""Project linear RGB through published R7 and R8 medulla assignments.

The three output values are model radiances. A receptor action spectrum,
its photon flux, transduction kinetics, and synaptic polarity are separate.
No pose, target, reward, attitude or flight-state input on the sampling path.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from .column_rays import read_map
from .registered_gaze import project_all


LOCK=Path(__file__).resolve().parents[1]/'reports/optic_column_sources.json'


def assigned_columns(anatomy):
    source,=[v for v in json.loads(LOCK.read_text())['files'] if v['url'].endswith('.xlsx')]
    with urlopen(source['url'],timeout=90) as response:
        content=response.read()
    if sha256(content).hexdigest()!=source['sha256']:
        raise ValueError('unexpected optic-column workbook')
    book=load_workbook(BytesIO(content),read_only=True,data_only=True)
    rows={}
    for side,sheet in [('L','Left OL'),('R','Right OL')]:
        raw=book[sheet].iter_rows(values_only=True)
        names=next(raw)
        for r in raw:
            row=dict(zip(names,r,strict=True))
            if not any(x is not None for x in r):
                continue
            match=re.fullmatch(r'ME_([LR])_col_(\d+)_(\d+)',row['column'])
            if not match or match[1]!=side:
                raise ValueError(('column',row['column']))
            key=(side,int(match[2]),int(match[3]))
            for role in ('R7','R8'):
                x=row[role]
                if int(x)!=float(x):
                    raise ValueError('nonintegral body')
                body=int(x)
                if body==-99:   # author missing-value code
                    continue
                if body not in anatomy.lookup or body in rows:
                    raise ValueError(('ambiguous inner photoreceptor',body))
                rows[body]=(role,key)
    book.close()
    return source,rows


class InnerFields:
    """Gather by body in actual compact graph order, with exact atlas joins."""
    def __init__(self,anatomy,shape):
        self.shape=tuple(shape)
        self.source,self.assigned=assigned_columns(anatomy)
        atlas=project_all(read_map(),self.shape)
        self.missing={}
        look={s:{k:i for i,k in enumerate(a[0])} for s,a in atlas.items()}
        selected=[]
        for body,(role,key) in self.assigned.items():
            side=key[0]
            if key not in look[side]:
                self.missing[body]=(side,role)
                continue
            selected.append((anatomy.lookup[body],body,role,side,look[side][key],
                             anatomy.kind[body] or '(untyped)'))
        selected.sort()
        if not selected:
            raise ValueError('no inner receptors on this map')
        indices,bodies,role,side,offsets,families=zip(*selected,strict=True)
        self.indices=np.array(indices,dtype=np.intp)
        self.bodies=np.array(bodies,dtype=np.int64)
        self.role,self.side,self.family=map(np.asarray,(role,side,families))
        self.routes={}
        for s,(_,_,sampler) in atlas.items():
            mask=self.side==s
            idx=np.asarray(offsets)[mask]
            self.routes[s]=(mask,sampler.rows[idx],sampler.columns[idx],sampler.weights[idx])
        self.indices.flags.writeable=False
        if not np.array_equal(anatomy.ids[self.indices],self.bodies):
            raise ValueError('mismatched compact body order')

    def frame(self,eyes):
        # Directed rounding of the nonnegative products and additions
        # encloses exact sampling at the existing FP64 interpolation weights.
        shape=(len(self.indices),3)
        mid=np.empty(shape)
        low=np.empty(shape)
        high=np.empty(shape)
        for side,rgb in [('L',eyes.left_rgb),('R',eyes.right_rgb)]:
            if (rgb.shape!=self.shape or rgb.dtype!=np.float32 or not np.isfinite(rgb).all()
                    or rgb.min()<0 or rgb.max()>1):
                raise ValueError('linear RGB eye frame required')
            m,rows,cols,weights=self.routes[side]
            terms=rgb[rows,cols]*weights[...,None]
            y=np.zeros((len(rows),3))
            z=y.copy()
            for term in np.moveaxis(terms,1,0):
                y=np.nextafter(y+np.nextafter(term,-np.inf),-np.inf)
                z=np.nextafter(z+np.nextafter(term,np.inf),np.inf)
            mid[m]=terms.sum(1)
            low[m]=y
            high[m]=z
        return mid,low,high
