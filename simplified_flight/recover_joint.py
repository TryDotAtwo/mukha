"""Recover the effective archived T4 currents for independent optical replay.

System identification of an executed equation, not a fit to flight success
or a measurement of glutamate reversal or gain in an animal.
"""
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import tarfile
from urllib.request import urlopen
from hashlib import sha256

import numpy as np

from .lamina_ort import LaminaOrt
from .dnovs2_phase_replay import REV, URL, SHA, DT_MS
from .t5_vs_opponency import GRAPH_ID, MEMBRANE_TAU_MS, DELAY_TICKS, REST_MV
from .vertical_input_replay import TOLERANCE, DECAY
from .resident_lamina_ort_check import PARAMETERS
from .t4_joint_assay import LEAK_MV, TARGET

GLU, ACH = 'Mi9_T4_joint','Mi1_Tm3_T4_joint'
LEAK = 1./MEMBRANE_TAU_MS
EA = -21.  # t4_joint_assay.resolve


@dataclass(frozen=True)
class Effective:
    rest: float
    glu: float
    ach: float
    reversal: float


def open_data():
    with urlopen(URL,timeout=90) as response:
        blob=response.read()
    if sha256(blob).hexdigest()!=SHA:
        raise ValueError('recording differs')
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as tar:
        def get(name):
            with tar.extractfile('result/population/'+name) as f:
                return f.read()
        meta=json.loads(get('result.json'))
        if (meta['graph_sha256']!=GRAPH_ID or meta['induction'] is not False
                or meta['dt_ms']!=DT_MS or meta['delay_ticks']!=DELAY_TICKS):
            raise ValueError('different profile')
        return meta,np.load(io.BytesIO(get('traces.npz')),allow_pickle=False)


def fractions(rows,prepared):
    """Occupancy fractions available at the start of each joint prepare."""
    out=[]
    for key,offset in ((GLU,0.),(ACH,18.)):
        pre,post,_,n=np.asarray(rows[key],dtype=np.int64).T
        if np.any(post!=TARGET):
            raise ValueError('joint target differs')
        owner=LaminaOrt(pre,post,n,dt_ms=DT_MS,delay_ticks=DELAY_TICKS,
                        baseline_pre_mv=REST_MV,release_midpoint_mv=REST_MV+offset,
                        **{**PARAMETERS,'max_rate_per_contact_ms':1./n.sum()})
        data=np.stack([prepared[x] for x in owner.source_indices],axis=1)
        g=np.empty(len(data))
        for t,u in enumerate(data):
            g[t]=owner.conductance_rate_per_ms[0]
            owner.advance(t,u,[REST_MV])
        out.append(g)
    return np.asarray(out)


def archived(rows,data,scene):
    cols=list(map(int,data['bodies']))
    def full(k):
        return np.concatenate((data['common_'+k],data[scene+'_'+k]))
    voltage=full('point_voltage')
    pre={r[0] for key in (GLU,ACH) for r in rows[key]}
    used=[cols.index(b) for b in pre|{TARGET}]
    if full('spikes')[:,used].any() or full('point_synapse')[:,used].any():
        raise ValueError('joint replay requires no ordinary impulse')
    h={b:np.r_[REST_MV,REST_MV+DECAY*(voltage[:-1,cols.index(b)]-REST_MV)] for b in pre}
    return fractions(rows,h),voltage[:,cols.index(TARGET)]


def identify(g,wave,rest):
    """Eliminate E_G by the common equilibrium and solve the remaining
    two effective rates using the exact interval mean membrane voltage.
    For fixed k the voltage increment is dt*phi(k*dt) times the total
    current/capacitance evaluated at the initial voltage.
    """
    x,y=g
    dx=x/x[0]
    before=np.r_[rest,wave[:-1]]
    dv=wave-before
    u=before-rest
    # The only unknowns are the two maximal g/C. Iterate the inverse
    # integrating factor. No regularization, phase or action objectives.
    a=np.stack((-x*u,(y-y[0]*dx)*(EA-rest)-y*u),axis=1)
    fallback=np.full_like(x,LEAK)
    if (not np.isfinite(a).all() or not np.any(dv)
            or np.linalg.matrix_rank(a)!=2):
        raise ValueError('joint T4 calibration insufficiently excited')
    k=fallback
    best=None
    for i in range(np.finfo(float).nmant):
        b=dv*k/(-np.expm1(-DT_MS*k))+LEAK*(u-(1.-dx)*(LEAK_MV-rest))
        (glu,ach),_,rank,s=np.linalg.lstsq(a,b,rcond=None)
        if rank!=2 or not np.isfinite([glu,ach]).all():
            raise ValueError('rank deficient joint T4')
        k_next=LEAK+glu*x+ach*y
        if np.any(k_next<=0):
            raise ValueError('nonpassive joint T4')
        if best is not None and np.array_equal(k,k_next):
            break
        k=k_next
        best=(glu,ach)
    if min(glu,ach)<=0:
        raise ValueError('negative effective rate')
    reversal=rest-(LEAK*(LEAK_MV-rest)+ach*y[0]*(EA-rest))/(glu*x[0])
    return Effective(*map(float,(rest,glu,ach,reversal))),float(s[0]/s[1])


def forward(g,model):
    x,y=g
    k=LEAK+model.glu*x+model.ach*y
    step=-np.expm1(-DT_MS*k)/k
    v=model.rest
    out=np.empty(len(k))
    for t in range(len(k)):
        v+=step[t]*(LEAK*(LEAK_MV-v)+model.glu*x[t]*(model.reversal-v)+model.ach*y[t]*(EA-v))
        out[t]=v
    if not np.isfinite(out).all() or out.max()>-45.:
        raise ValueError('joint T4 left silent regime')
    return out


def recover(meta,data):
    rows=meta['pairs_replaced']
    rest=meta['population_route']['joint_baseline_and_midpoint_mv']
    errors={}
    for scene in ('positive','negative'):
        g,wave=archived(rows,data,scene)
        if scene=='positive':
            model,condition=identify(g,wave,rest)
            print('EFFECTIVE',json.dumps(vars(model)),condition,flush=True)
        pred=forward(g,model)
        error=np.abs(pred-wave)
        errors[scene]=dict(max_abs_error_mv=float(error.max()),swing_mv=float(np.ptp(wave)))
        print('FORWARD',scene,json.dumps(errors[scene]),flush=True)
        if error.max()>TOLERANCE or np.ptp(wave)<=TOLERANCE:
            raise ValueError(('failed joint reconstruction',scene,int(error.argmax())))
    return model,dict(effective=vars(model),condition=condition,errors=errors)


if __name__=='__main__':
    meta,data=open_data()
    _,summary=recover(meta,data)
    output=Path('vertical')
    output.mkdir(exist_ok=True)
    (output/'recovery.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
