"""Test necessary voltage range and slew bounds without assuming the light waveform.

The only comparisons here are between within-trace voltage differences
from one photoreceptor and the isolated response to arbitrary pixels.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from .flight_vision import DEFAULT_DV_MV
from .resident_lamina_ort_check import CONTRAST_GAIN
from .thermal_escape_replay import A,DT_MS,THRESHOLD,REST


def bound():
    q=CONTRAST_GAIN*DEFAULT_DV_MV
    width=q/(1-A)
    ceiling=(THRESHOLD-REST)/A
    if width>ceiling:
        raise ValueError('pixel range could cross point threshold')
    return dict(tick_ms=DT_MS,increment_range_mv=q,decay=A,range_mv=width,
                unreset_ceiling_mv=ceiling)


def metric(v,dt,lim):
    gap=round(dt/DT_MS)
    if gap*DT_MS!=dt:raise ValueError('unmatched sample period')
    # Difference of voltages n ticks apart is bounded by M*(1-a**n).
    # Find minimum M consistent with every such inequality, without fitting.
    span=float(np.ptp(v))
    best=None
    for lag in range(1,len(v)):
        dv=abs(v[lag:]-v[:-lag])
        i=int(np.argmax(dv))
        required=float(dv[i])/(1-A**(gap*lag))
        if best is None or required>best['required_range']:
            best=dict(required_range=required,lag_ms=dt*lag,samples=[i,i+lag],
                      jump=float(dv[i]),bound_mv=lim['range_mv']*(1-A**(gap*lag)))
    return dict(peak_to_peak=span,largest_necessary_range=best,
                isolated_range_violation=span>lim['range_mv'],
                unreset_range_violation=span>lim['unreset_ceiling_mv'])


def inspect(ws,entry,lim):
    n=entry['trial_columns']
    values=list(ws.values)
    numeric=lambda z:type(z) in (int,float) and np.isfinite(z)
    valid=[j for j,row in enumerate(values) if sum(map(numeric,row))>=n+2]
    if len(valid)!=entry['samples'] or valid!=list(range(valid[0],valid[0]+len(valid))):
        raise ValueError(('response rows',ws.title,len(valid)))
    rows=[values[j] for j in valid]
    cols=[i for i,col in enumerate(zip(*rows)) if all(map(numeric,col))]
    data=np.array([[r[j] for j in cols] for r in rows],np.float64)
    labels={get_column_letter(j+1):[str(r[j]) for r in values[:valid[0]] if r[j]!=None] for j in cols}
    print('LAYOUT',ws.title,valid[0],len(cols),labels if len(cols)<2*n else list(labels)[:n],flush=True)
    # Match the contiguous repeat block to the reported mean. The size
    # of the block comes from the source audit, not the outcome.
    fits=[]
    for i in range(len(cols)-n+1):
        y=data[:,i:i+n].mean(1)
        for j in range(len(cols)):
            if not i<=j<i+n:fits.append((float(abs(y-data[:,j]).max()),i,j))
    fits.sort()
    error,i,j=fits[0]
    name=lambda k:get_column_letter(cols[k]+1)
    m=data[:,i:i+n]
    voltage=m.mean(1)
    between=np.ptp(m,axis=0)
    result=dict(sheet=ws.title,trial_range=[name(i),name(i+n-1)],mean_column=name(j),
                maximum_mean_difference=error,alternative_difference=fits[1][0],
                column_headers=labels,samples=len(m),dt_ms=entry['dt_ms'],
                trial_peak_to_peak=[float(between.min()),float(between.max())],
                **metric(voltage,entry['dt_ms'],lim))
    print('EXTENT',ws.title,{k:v for k,v in result.items() if k!='column_headers'},flush=True)
    return result


def run():
    ref=json.loads(Path('reports/juusola_r16_reference_audit.json').read_text())
    lim=bound()
    print('PIXEL_LIMIT',lim,flush=True)
    with urlopen(ref['source_url'],timeout=60) as response:
        original=response.read()
    if sha256(original).hexdigest()!=ref['file_sha256']:raise ValueError('different workbook')
    book=load_workbook(BytesIO(original),data_only=True,read_only=True)
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    items=[inspect(book[x['sheet']],x,lim) for x in ref['sheets']]
    doc=dict(source=ref['source_url'],protocol=ref['scope'],model=lim,observations=items,
             scope='isolated pixel increment model, conditional on voltage units and column mapping',
             absolute_observer='unconfirmed until source headers and figure checked',
             fitted=False,network_comparison=False)
    (out/'range.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
