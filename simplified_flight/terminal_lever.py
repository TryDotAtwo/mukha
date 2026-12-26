"""Single-axis mechanical consequences of source substitutions with frozen feedback."""
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np

from .terminal_substitution import GRAPH_ID,published
from .live_thermal_bench import MOTOR_BODIES,mechanical_control,source_body


def main(thermal):
    parent=json.loads(Path('parent/swap.json').read_text())
    if parent['graph']!=GRAPH_ID:raise ValueError('wrong graph')
    root=Path('resources')
    root.mkdir(exist_ok=True)
    xml=source_body(root)
    # Retain the actual full body order used by the pilot and recorded motor reader.
    a,_,_,_=published(root)
    @lru_cache(None)
    def applied(angle,spikes,end):
        m=np.asarray(spikes,dtype=np.int64).reshape(-1,2)
        _,vehicle=mechanical_control(a,xml,angle,m,end)
        return vehicle[:,1:].copy()
    comparisons=[]
    for key,trials in parent['trials'].items():
        if key.split('-',1)[0]!=thermal:continue
        motors={int(y):r for y,r in trials.items() if int(y) in MOTOR_BODIES}
        if not motors:raise ValueError('no pitch motor')
        n,={r['stop'] for r in motors.values()}
        def pattern(stim,donor,kind):
            rows=[]
            for y,data in motors.items():
                times=data['parent'][stim]
                if kind is not None:
                    item,=[v for v in data['swaps'] if v['stimulus']==stim and v['donor']==donor]
                    if kind in item['responses']:times=item['responses'][kind][0]
                rows.extend((t,y) for t in times)
            return tuple(sorted(rows))
        for case in next(iter(motors.values()))['swaps']:
            k,d=case['stimulus'],case['donor']
            angle=float(k)
            live=pattern(k,None,None)
            blank=pattern(d,None,None)
            for name in parent['earlier_common']:
                replaced=pattern(k,d,name)
                row=dict(condition=key,angle=angle,reference=d,kind=name,motor_changed=replaced!=live)
                # Identical commands follow directly from identical entire motor histories.
                if replaced==live and blank==live:
                    row.update(peak=0.,full=0.,residual=0.,delta_mae_deg=0.,final_error_delta_deg=0.)
                else:
                    a0=applied(angle,live,n)
                    alt=applied(angle,replaced,n)
                    ref=applied(angle,blank,n)
                    err=np.rad2deg(abs(alt[:,1])-abs(a0[:,1]))
                    row.update(peak=float(abs(alt[:,0]-a0[:,0]).max()),
                               full=float(abs(ref[:,0]-a0[:,0]).max()),
                               residual=float(abs(ref[:,0]-alt[:,0]).max()),
                               delta_mae_deg=float(np.mean(err)),final_error_delta_deg=float(err[-1]),
                               first_different_step=next((i+1 for i,v in enumerate(alt[:,0]-a0[:,0]) if v),None))
                comparisons.append(row)
        print('MECHANICAL',key,applied.cache_info(),flush=True)
    if not comparisons:raise ValueError('empty comparison')
    for blind in (True,False):
        subset=[r for r in comparisons if (r['reference']=='blind')==blind]
        delta=[r['delta_mae_deg'] for r in subset]
        print('STICK_SWAP',thermal,('blind' if blind else 'opposite'),len(subset),
              sum(r['motor_changed'] for r in subset),sum(r['peak']>0 for r in subset),
              sum(r['full']>0 for r in subset),sum(r['residual']==0 and r['full']>0 for r in subset),
              sum(x<0 for x in delta),sum(x>0 for x in delta),min(delta),max(delta))
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/'lever.json').write_text(json.dumps(dict(graph=GRAPH_ID,rows=comparisons),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':main(sys.argv[1])
