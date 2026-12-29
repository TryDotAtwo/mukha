"""Subject-weighted responses and uncertainty from recorded command timing."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from .aotu_electrical import ARCHIVES


def means(rows,field):
    z = [r[field] for r in rows if r[field] is not None]
    if not z:
        return None
    a = np.asarray(z,dtype=float)
    return dict(n=len(a),mean=a.mean(axis=0).tolist(),minimum=a.min(axis=0).tolist(),
                maximum=a.max(axis=0).tolist(),
                sem=(a.std(axis=0,ddof=1)/np.sqrt(len(a))).tolist() if len(a)>1 else None)


def summarize(d):
    files = d['animals']
    all_rows = defaultdict(list)
    matched = defaultdict(list)
    signals = ('baseline_rate','pulse_hz','sham_hz','difference_hz','early_mv','late_mv',
               'mean_mv','delta_forward')
    failures = []
    nbad = n_ok = n_depart = detected = contrary = 0
    omission = defaultdict(int)
    for subject,r in files.items():
        rows = r['responses']
        for u in r['detector']:
            if u['compatible']:
                n_ok+=1
                n_depart+=u['bins']
                detected+=u['detections']
                if not u['point_spacing']['feasible']:
                    contrary+=1
            else:
                nbad+=1
                failures.append((subject,u))
        for k,v in r['omitted'].items():
            omission[k]+=v
        by_dose = defaultdict(dict)
        for x in rows:
            key = x['dose_pa']
            if x['condition'] in by_dose[key]:
                raise ValueError('duplicate dose for subject')
            by_dose[key][x['condition']] = x
            all_rows[x['condition'],key].append(x)
        for k,x in by_dose.items():
            if set(x)=={'off','on'}:
                matched[k].append({z:x['on'][z]-x['off'][z]
                                   for z in signals if z!='delta_forward'})
    combined = []
    for (state,dose),rows in sorted(all_rows.items()):
        res = dict(condition=state,dose_pa=dose,n_arms=len(rows),steps=sum(x['n'] for x in rows))
        for z in signals:
            res[z] = means(rows,z)
        if dose<0:
            for z in ('resistance_effective_mohm','early_prediction_mv','residual_mv'):
                res[z] = means(rows,z)
            res['more_negative_at_early_sample'] = sum(x['residual_mv'][1]<0 for x in rows)
            res['less_negative_at_early_sample'] = sum(x['residual_mv'][0]>0 for x in rows)
        if all('pulse_event_sum' in x for x in rows):
            res['event_count_interval'] = np.sum([x['pulse_event_sum'] for x in rows],axis=0).tolist()
            res['steps_no_pulse_detections'] = sum(x['silent_steps'] for x in rows)
        combined.append(res)
    return dict(type=d['type'],files=sorted(files),conditions=combined,
                on_minus_off={k:{z:means(r,z) for z in r[0]} for k,r in matched.items()},
                missing=omission,detector=dict(compatible=n_ok,bins=n_depart,detected=detected,
                      incompatible=nbad,spacing_incompatible=contrary,
                      first_failure=failures[0] if failures else None))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    all_reports = {}
    for kind in ARCHIVES:
        path = folder/(kind+'_electrical.json')
        full = json.loads(path.read_text())
        if full['type']!=kind or full['md5']!=ARCHIVES[kind]:
            raise ValueError('mismatched experiment')
        data = summarize(full)
        all_reports[kind] = data
        print(kind,len(data['files']),data['missing'],data['detector'])
        for row in data['conditions']:
            print(row['condition'],row['dose_pa'],row['n_arms'],row['steps'],
                  [round(row[k]['mean'],3) for k in ('baseline_rate','difference_hz',
                            'early_mv','late_mv')],row.get('steps_no_pulse_detections'),
                  row.get('more_negative_at_early_sample'),row.get('less_negative_at_early_sample'))
    (folder/'aotu_responses.json').write_text(json.dumps(all_reports,allow_nan=False,indent=2)+'\n')
