"""Apply the pre-existing time-domain torque measure to a separate intervention."""
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import yaml

from .torque_retention import SIDES, WINDOW, get, trial, file_url

REG='https://epub.uni-regensburg.de/59672/1/b1b3_apkc.yml'
DOI='https://doi.org/10.5283/epub.59672'
CONTROL='aPKC_WTB'
INTERVENTIONS=('b1>aPKC','b3>aPKC')


def contrast(samples,arm,clock,key):
    by_side={}
    for s in SIDES:
        c,t=([q[clock] for q in samples[g].values() if q['assigned']==s] for g in (CONTROL,arm))
        if not c or not t:
            raise ValueError(('missing side',arm,s))
        series=[np.array([r[key] for r in group]) for group in (c,t)]
        delta=float(series[0].mean()-series[1].mean())
        # Unresolved measured durations can each add or subtract to this index.
        uncertainty='indeterminate' if key=='change' else 'adjusted_indeterminate'
        radius=float(sum(np.mean([r[uncertainty] for r in group]) for group in (c,t)))
        se=None
        if all(len(arr)>1 for arr in series):
            se=math.sqrt(sum(arr.var(ddof=1)/len(arr) for arr in series))
        by_side[s]=dict(n_control=len(c),n_test=len(t),control=float(series[0].mean()),
                        test=float(series[1].mean()),delta=delta,unresolved=radius,se=se)
    m=len(by_side)
    se=None
    if all(v['se'] is not None for v in by_side.values()):
        se=math.sqrt(sum(v['se']**2 for v in by_side.values()))/m
    row={k:sum(v[k] for v in by_side.values())/m for k in ('control','test','delta','unresolved')}
    row['se']=se
    return dict(sides=by_side,balanced=row)


def run(out):
    header=get(REG)
    roster=yaml.safe_load(header)['resources']
    samples={group['name']:{} for group in roster}
    if set(samples)!={CONTROL,*INTERVENTIONS} or len(samples)!=len(roster):
        raise ValueError('unexpected intervention labels')
    report=dict(doi=DOI,manifest=REG,manifest_sha256=sha256(header).hexdigest(),
                window=WINDOW,rows=samples,missing={},summary={})
    planned={g['name']:len(g['data']) for g in roster}
    print('MOTOR_ROSTER',planned,flush=True)
    hashes=set()
    names=set()
    for group in roster:
        name=group['name']
        store=samples[name]
        for filename in group['data']:
            if filename in names:
                raise ValueError('duplicate item')
            names.add(filename)
            try:
                record=trial(get(file_url(REG,filename)))
            except (OSError,ValueError,KeyError,AttributeError,IndexError) as exc:
                message=str(exc)[:250]
                report['missing'][filename]=message
                print('MOTOR_MISSING',filename,message,flush=True)
                if isinstance(exc,HTTPError) and exc.code in (403,429):
                    break
                if not hashes and not isinstance(exc,OSError):
                    break
                continue
            if record['sha256'] in hashes:
                raise ValueError('duplicate trace')
            hashes.add(record['sha256'])
            store[filename]=record
        print('MOTOR_GROUP',name,len(store),{s:sum(t['assigned']==s for t in store.values()) for s in SIDES},flush=True)
    full=all(len(samples[g])==n for g,n in planned.items())
    report.update(roster=planned,complete=full)
    if full:
        for arm in INTERVENTIONS:
            for clock in ('measured','scheduled'):
                for key in ('change','adjusted'):
                    entry=contrast(samples,arm,clock,key)
                    report['summary'][arm+'_'+clock+'_'+key]=entry
                    print('MOTOR_EFFECT',arm,clock,key,entry['balanced'],
                          [v['delta'] for v in entry['sides'].values()],flush=True)
    out.mkdir(exist_ok=True)
    (out/'motor_torque.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not full:
        raise RuntimeError('Incomplete source or incompatible protocol. No intervention estimates.')


if __name__=='__main__':
    run(Path('vertical'))
