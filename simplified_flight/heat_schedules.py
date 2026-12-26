"""Partition all viable threshold intervals without choosing a threshold.

A leaf represents exactly one sequence of heat commands under this runtime.
Snapshot only genuine forks.  Outcomes never select the controller.
"""
from itertools import product
import json
from math import degrees
import os
from pathlib import Path
from time import perf_counter


def tasks(inputs):
    for row in inputs['summary']:
        if row['view']!='visual' or not row['nonempty']: continue
        for c in inputs['cases']:
            if (c['variant'],c['view'])==(row['variant'],row['view']):
                yield dict(variant=row['variant'],tilt=c['tilt'],n=c['n'],
                           a=row['lower_rad'],b=row['upper_rad'])


def run(item,inputs):
    from .pitch_session import setup,BASE,WARM,DT_S,PPL,MOTOR_BODIES
    from .flight_reinforcement import VP2
    from .learning_gate import _error_rad
    from .signed_heat_pulse import PARENT_S
    if inputs['start_s']!=PARENT_S or inputs['induction'] is not False:raise ValueError('unrelated prefix')
    target=inputs['target_rad']
    sim,context,monitor=setup(Path('resources'),'sham-'+item['variant'],float(item['tilt']),
                              reuse=False,occluded=False)
    if sim.plant.dt!=inputs['step_s']: raise ValueError('wrong action clock')
    key=(item['variant'],item['tilt'],'visual')
    ref,=[c for c in inputs['cases'] if (c['variant'],c['tilt'],c['view'])==key]
    n=item['n']
    c=sim.pilot.circuit
    observed=set(MOTOR_BODIES)|set(PPL)|{b for _,b,_ in VP2}
    start=round(PARENT_S/DT_S)
    if start%sim.neural_ticks: raise ValueError('bad warm onset')
    while c.tick<start:
        sim.advance(induction=False,temperature_c=BASE)
    leaves=[]
    steps=0
    seen=set()
    def walk(lo,hi,schedule,errors,events):
        nonlocal steps
        j=len(schedule)
        current=_error_rad(sim.plant.pitch_rad,target)
        if c.tick!=start+sim.neural_ticks*j or not lo<hi:
            raise ArithmeticError('fork clock or interval')
        if j==n:
            leaves.append(dict(left=lo,right=hi,commands=schedule,errors=errors,
                               events=events,end_rad=sim.plant.pitch_rad))
            return
        # Check the actually used all-hot/cold prefix at the consumer on
        # this host. The reference is used only to validate the domain.
        for bit,field in [('0','cold_deg'),('1','hot_deg')]:
            if j==schedule.count(bit):
                seen.add((bit,j))
                if degrees(current)!=ref[field][j]:
                    raise ArithmeticError(('prefix changed',j,bit,degrees(current),ref[field][j]))
        choices=[(x,y,bit) for x,y,bit in ((lo,min(hi,current),'1'),(max(lo,current),hi,'0')) if x<y]
        saved=sim.checkpoint() if len(choices)>1 else None
        for k,(a,b,bit) in enumerate(choices):
            if k: sim.restore(saved)
            before=len(c.journal)
            sim.advance(induction=False,temperature_c=WARM if bit=='1' else BASE)
            steps+=1
            recent=[(t,cell) for t,cell in c.journal[before:] if cell in observed]
            walk(a,b,schedule+bit,errors+[current],events+recent)
    began=perf_counter()
    walk(item['a'],item['b'],'',[],[])
    edge=item['a']
    for row in leaves:
        if edge!=row['left'] or len(row['commands'])!=n:raise ValueError('missing interval')
        edge=row['right']
        for flag,err in zip(row['commands'],row['errors'],strict=True):
            if not (row['right']<=err if flag=='1' else row['left']>=err):
                raise ArithmeticError('command not valid throughout interval')
    if edge!=item['b']: raise ArithmeticError('incomplete domain')
    result=dict(item=item,context=context,step_s=sim.plant.dt,steps=steps,prefixes=len(seen),
                seconds=perf_counter()-began,leaves=leaves,motors=list(MOTOR_BODIES),ppl=list(PPL))
    print('SCHEDULES',item,len(leaves),steps,result['seconds'],
          'dose',sorted(set(row['commands'].count('1') for row in leaves)),
          'ppl',sorted(set(sum(b in PPL for t,b in row['events']) for row in leaves)),flush=True)
    return result


def pair(rows):
    cases=[]
    for var in sorted(set(r['item']['variant'] for r in rows)):
        x,y=sorted([r for r in rows if r['item']['variant']==var],key=lambda r:float(r['item']['tilt']))
        if x['context']['circuit']!=y['context']['circuit'] or x['step_s']!=y['step_s']:
            raise ValueError('different circuits')
        prev=x['item']['a']
        for (i,p),(j,q) in product(enumerate(x['leaves']),enumerate(y['leaves'])):
            a,b=max(p['left'],q['left']),min(p['right'],q['right'])
            if not a<b: continue
            if a!=prev:raise ValueError('joint interval missing')
            prev=b
            s,t=p['commands'],q['commands']
            doses=[v.count('1') for v in (s,t)]
            if len(set(s))!=2 or len(set(t))!=2:raise ValueError('scheduled change absent')
            ok=s!=t and doses[0]==doses[1]
            cases.append(dict(variant=var,left=a,right=b,indices=[i,j],doses=doses,
                              same=s==t,eligible=ok))
            if ok:print('DISTINCT_MATCHED',var,degrees(a),degrees(b),s,t)
        if prev!=x['item']['b']:raise ValueError('uncovered last interval')
    print('DOSE_RESULT',len(cases),sum(p['eligible'] for p in cases),
          'min_delta_steps',min((abs(p['doses'][0]-p['doses'][1]) for p in cases if not p['same']),default=None))
    return dict(cases=cases,scope='induction off, paired thermal command patterns only')


def main():
    import sys
    inputs=json.loads(Path('switch.json').read_text())
    batch=list(tasks(inputs))
    mode=sys.argv[1]
    if mode=='make':
        if not batch: print('No compatible training start.')
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('jobs='+json.dumps(list(range(len(batch)))),file=f)
        return
    if mode=='pair':
        rows=[json.loads(Path(f'side-{k}.json').read_text()) for k in range(len(batch))]
        if [r['item'] for r in rows]!=batch: raise ArithmeticError('job mismatch')
        value=pair(rows)
        path=Path('dose.json')
    else:
        k=int(mode)
        value=run(batch[k],inputs)
        path=Path(f'side-{k}.json')
    path.write_text(json.dumps(value,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
