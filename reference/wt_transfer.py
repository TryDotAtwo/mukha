"""Direct WT transfer at the authors' selected 1 kHz matrix timestamps."""
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq
from .dark_conductance import LI_V, E_SYN, dark, slope
from .absorbed_photons import AREA_FACTOR,membrane
from .grouped_vistrans import DT

PIN='a207530b6ad7377d63a779f2842ffce7f6f1c5c4'
BLOBS={"NS_xf_BG105_MacroC":"c5dd5c6a94055d2afcbf51eecff5999cfb081240","SKVol":"977227bc6846ecb7ed73256ead0b595d9ad87578","SKsloVol":"a528bc989edb275d789e4487612fc24a979fcd4c","WTVol":"221f8f638fbf280e611f2f150c670040baacb309","sloVol":"a9802930b2c7dde30a84121e94d81df5285aa2a9"}
N=980
HZ=1000
SUB=round(1./(HZ*DT))
WT_INITIAL=-65.


def matrix(name):
    url=f'https://raw.githubusercontent.com/JuusolaLab/SK_Slo_Paper/{PIN}/{name}.mat'
    with urlopen(url,timeout=60) as f:raw=f.read()
    if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=BLOBS[name]:
        raise ValueError('different published Matlab input')
    content=loadmat(BytesIO(raw))
    fields=[key for key in content if not key.startswith('__')]
    if len(fields)!=1:raise ValueError(('ambiguous published input',name,fields))
    print('LI_FIELD',name,fields[0],flush=True)
    a=content[fields[0]]
    print('LI_INPUT',name,a.shape,a.dtype,flush=True)
    if a.ndim!=2 or len(a)<N or not a.shape[1] or a.dtype.kind!='f' or not np.isfinite(a).all():
        raise ValueError('bad published signal')
    return a


def backgrounds():
    root=brentq(lambda v: slope(v)[0],-85.,0.)
    I=slope(LI_V)[0]
    return {'isolated':(root,0.,None),
            'current':(LI_V,I,None),
            'tonic':(LI_V,0.,(I/(E_SYN-LI_V),E_SYN))}


def solve(current,initial,bias,tonic):
    state=dark(initial)
    history=[initial]
    for amp in current[:-1]:
        for _ in range(SUB):
            state=membrane(state,0,feedback=(amp+bias)/AREA_FACTOR,tonic=tonic)
        history.append(state[0])
    return np.array(history)


def stats(v,y):
    err=v-y
    return dict(mean_mv=float(v.mean()),std_mv=float(v.std()),bias_mv=float(err.mean()),
                mae=float(abs(err).mean()),centered_mae=float(abs(err-err.mean()).mean()),
                zero_lag_r=float(np.corrcoef(v,y)[0,1]) if v.std()>0 and y.std()>0 else None)


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    current=matrix('NS_xf_BG105_MacroC').mean(axis=1)[-N:]
    if current.std()==0 or HZ*DT*SUB!=1:raise ValueError('unusable current or sample clock')
    candidates=backgrounds()
    all_cases={}
    for name,(v,bias,g) in candidates.items():
        all_cases[name]=solve(current,v,bias,g)
        all_cases[name+'_same_start']=solve(current,WT_INITIAL,bias,g)
    if np.array_equal(all_cases['current'],all_cases['tonic']):raise AssertionError('no discrimination')
    np.savez_compressed(out/'prediction.npz',time_ms=np.arange(N),**all_cases)
    # First access to recordings is after the last forward calculation.
    measured=matrix('WTVol')[:N,:].T
    cases={key:[stats(x,y) for y in measured] for key,x in all_cases.items()}
    for key,rows in cases.items():
        print('LI_SCORES',key,[(round(r['mae'],5),round(r['centered_mae'],5),
              round(r['zero_lag_r'],4) if r['zero_lag_r'] is not None else None) for r in rows],flush=True)

    def better(a,b):
        return all(r[k]<s[k] for r,s in zip(cases[a],cases[b],strict=True) for k in ('mae','centered_mae'))
    pair={}
    for start in ('','_same_start'):
        pair[start or 'at_equilibrium']={a+'_beats_'+b:better(a+start,b+start)
              for a in candidates for b in candidates if a!=b}
    reference=[dict(mean_mv=float(y.mean()),std_mv=float(y.std()),
                    constant_rest_mae=float(abs(y-LI_V).mean()),
                    centered_constant_mae=float(abs(y-y.mean()).mean())) for y in measured]
    print('LI_OBS',[(round(r['mean_mv'],4),round(r['std_mv'],4)) for r in reference],flush=True)
    print('LI_COMPARE',pair,flush=True)
    result=dict(source_revision=PIN,blobs=BLOBS,measured_columns=len(measured),
                samples=N,sample_hz=HZ,conditions=candidates,comparison=pair,
                reference=reference,errors_mv=cases,animal_identity_confirmed=False,
                current_is_simulated=True,response_specific_fit=False,biological_acceptance=False)
    (out/'forward.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
