"""Post-training torque preference at a declared delay from reinforcement offset.

Use timestamped single-fly XML. Keep the counterbalanced heat assignments
and the two baselines. No fit to any group or individual outcome.
"""
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from defusedxml import ElementTree as ET
import numpy as np
import yaml

REG='https://epub.uni-regensburg.de/54804/1/torquetest_twogroups.yml'
SOURCE='https://doi.org/10.5283/epub.54804'
DTS='19d1393ca4140143c84e93a58cfc09d57b6fa571'
EXAMPLE=f'https://raw.githubusercontent.com/brembslab/DTSevaluations/{DTS}/example_data/Self-learning/pavlovmut_long.yml'
WINDOW=(10,40)  # simplified_flight/thermosensory_probe.md
SIDES={'left_torque':1, 'right_torque':-1}


def get(url):
    request=Request(url,headers={'Accept':'*/*'})
    with urlopen(request,timeout=60) as response:
        return response.read()


def file_url(manifest,filename):
    if Path(filename).name!=filename or urlsplit(filename).scheme or not filename.endswith('.xml'):
        raise ValueError('unexpected archive filename')
    return urljoin(manifest,filename)


def trial(raw):
    root=ET.fromstring(raw)
    experiment=root.find('metadata/experiment')
    if experiment.attrib['type'].lower()!='torquemeter':
        raise ValueError('not a torque meter')
    periods=root.findall('sequence/period')
    # Select exactly the four contiguous no-heat, training, test, training,
    # test transitions of Table 3 without depending on absolute row offsets.
    labels=[(j,int(p.findtext('outcome'))) for j,p in enumerate(periods,1)
            if p.findtext('type').strip()=='yt']
    if [v for _,v in labels]!=[0,0,1,1,0,1,1,0,0] or labels[-1][0]-labels[0][0]!=len(labels)-1:
        raise ValueError(('incompatible training sequence',labels))
    indices=[j for j,v in labels]
    trained={periods[j-1].findtext('contingency').strip() for j,v in labels if v}
    if len(trained)!=1 or not trained<=SIDES.keys():
        raise ValueError(('punishment side',sorted(trained)))
    side=trained.pop()
    duration=np.array([int(p.findtext('duration')) for p in periods])
    if not np.all(duration[np.array(indices)-1]==120):
        raise ValueError(('duration mismatch',duration.tolist()))
    series=root.find('timeseries')
    variables=series.findall('variables/variable')
    names=[p.findtext('type') for p in variables]
    unit=variables[names.index('time')].findtext('unit')
    time_factor={'ms':.001,'s':1.}[unit]
    data=np.loadtxt(StringIO(series.findtext('csv_data')))
    if data.ndim!=2 or data.shape[1]!=len(names) or not np.isfinite(data).all():
        raise ValueError('invalid time-series table')
    t=data[:,names.index('time')]*time_factor
    value=data[:,names.index('torque')]
    label=data[:,names.index('period')]
    if label[0] not in (0,1) or not np.all(label==np.floor(label)) or np.any(np.diff(label)<0):
        raise ValueError('period order')
    label=label-label[0]+1
    if np.any(np.diff(t)<0):
        raise ValueError('nonmonotone timestamps')
    t=t-t[0]
    outcome=data[:,names.index('outcome')] if 'outcome' in names else None
    def observe(p,*,nominal=False,window=WINDOW):
        mask=label==p
        if not mask.any() or not np.any(label==p+1):
            raise ValueError(('missing phase',p))
        if outcome is not None and np.any(outcome[mask]!=0):
            raise ValueError(('reinforcement during probe',p))
        origin=duration[:p-1].sum() if nominal else t[mask][0]
        start,end=(origin+x for x in window)
        # Integrate the piecewise constant measured sign, with exact clipping
        # at both exposure boundaries. Do not count samples as animals.
        dt=np.maximum(0.,np.minimum(t[1:],end)-np.maximum(t[:-1],start))
        dt[~mask[:-1]]=0.
        span=end-start
        y=np.sign(value[:-1])*SIDES[side]
        up=float(dt[y>0].sum())
        down=float(dt[y<0].sum())
        unresolved=max(0.,span-up-down)
        return ((up-down)/span,unresolved/span)
    p0,p1,_,_,test1,_,_,post,_=indices
    def estimate(nominal=False):
        (early,z0),(pre,z1),(inter,zi),(after,z2)=[observe(p,nominal=nominal) for p in (p0,p1,test1,post)]
        return dict(first_pre=early,pre=pre,middle=inter,post=after,
                    drift=pre-early,change=after-pre,
                    adjusted=(after-pre)-(pre-early),indeterminate=z1+z2,
                    adjusted_indeterminate=z0+2*z1+z2)
    marks={int(i):float(t[label==i][0]-duration[:i-1].sum()) for i in indices}
    if 'outcome' in names:
        role='observed and sequence off'
    else:
        role='sequence off only'
    return dict(assigned=side,pre_period=p1,post_period=post,clock=unit,
        hz=float(experiment.findtext('sample_rate')),samples=len(t),
        max_gap_s=float(np.diff(t).max()),marker_offsets_s=marks,heat=role,
        measured=estimate(),scheduled=estimate(True),sha256=sha256(raw).hexdigest())


def summarize(rows):
    out={}
    for clock in ('measured','scheduled'):
        groups={side:[r[clock] for r in rows if r['assigned']==side] for side in SIDES}
        if any(not g for g in groups.values()):
            raise ValueError('both assigned sides required')
        def stats(g):
            d=np.array([r['change'] for r in g])
            means={k:float(np.mean([r[k] for r in g])) for k in g[0]}
            means.update(n=len(g),improved=int((d>0).sum()),worsened=int((d<0).sum()),
                         se=float(d.std(ddof=1)/math.sqrt(len(d))) if len(g)>1 else None)
            return means
        s={side:stats(group) for side,group in groups.items()}
        s['balanced']={k:float(np.mean([r[k] for r in s.values()])) for k in groups['left_torque'][0]}
        out[clock]=s
    return out


def inspect_source(url,*,example=False):
    blob=get(url)
    source=yaml.safe_load(blob)
    plan={}
    for group in source['resources']:
        if example:
            if group['title']!='WTBerlin':
                continue
            expected=None
        else:
            expected={'left':'left_torque','right':'right_torque'}[group['name']]
        for name in group['data']:
            if name in plan:
                raise ValueError(('duplicated record',name))
            plan[name]=expected
    if not plan:
        raise ValueError('no applicable recordings')
    print('TORQUE_ROSTER',url,len(plan),flush=True)
    rows={}
    failed={}
    for name,side in plan.items():
        try:
            raw=get(file_url(url,name))
            record=trial(raw)
            if side and side!=record['assigned']:
                raise ValueError(('different XML and roster side',name,side,record['assigned']))
            rows[name]=record
        except Exception as exc:
            reason=str(exc).splitlines()[0][:320]
            failed[name]=reason
            if len(failed)==1:
                print('TORQUE_ERROR',name,reason,flush=True)
            if not rows and isinstance(exc,(OSError,TimeoutError)):
                break
    if len({r['sha256'] for r in rows.values()})!=len(rows):
        raise ValueError('identical records')
    result=dict(url=url,sha256=sha256(blob).hexdigest(),protocol=source['experiment']['name'],
                roster_size=len(plan),unresolved=failed,attempted=len(failed)+len(rows),
                rows=rows,complete=len(rows)==len(plan))
    if result['complete']:
        result['summary']=summarize(list(rows.values()))
        for clock,stats in result['summary'].items():
            print('TORQUE_RESULT',clock,json.dumps(stats),flush=True)
    print('TORQUE_CHECK',url,len(rows),len(plan),len(failed),flush=True)
    return result


def main():
    output=Path('vertical')
    output.mkdir(exist_ok=True)
    report=dict(article_dataset=SOURCE,window_s=WINDOW,
                claim='recorded yaw torque only, no leg or simulation claim',sets={})
    for name,url in [('fig4',REG),('author_example',EXAMPLE)]:
        try:
            record=inspect_source(url,example=(name=='author_example'))
        except Exception as exc:
            record=dict(complete=False,issue=str(exc).splitlines()[0][:320])
            print('TORQUE_SOURCE',name,record['issue'],flush=True)
        report['sets'][name]=record
        (output/'torque.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if record['complete']:
            break


if __name__=='__main__':
    main()
