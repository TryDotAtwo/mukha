"""Thermal exchange with arms branched from one embodied state per recipient."""
import json
import os
from pathlib import Path
import sys


def assignments():
    variants={}
    for path in Path('.').glob('side-*.json'):
        r=json.loads(path.read_text())
        variants.setdefault(r['item']['variant'],[]).append(r)
    for case in json.loads(Path('dose.json').read_text())['cases']:
        if case['eligible']:
            arms=sorted(variants[case['variant']],key=lambda r:float(r['item']['tilt']))
            pair=[(r,r['leaves'][i]) for r,i in zip(arms,case['indices'],strict=True)]
            for own,donor in (pair,pair[::-1]):
                yield case,own,donor


def run(case,own,donor):
    import numpy as np
    from pyarrow.feather import read_table
    from .pitch_session import setup,BASE,WARM,PARENT_S,DT_S,PPL,MOTOR_BODIES
    from .flight_reinforcement import VP2
    from .learning_gate import _error_rad
    root=Path('resources')
    row,ref=own
    s,t=ref['commands'],donor[1]['commands']
    if len(s)!=len(t) or s==t or s.count('1')!=t.count('1'):raise ValueError('invalid donor')
    first=next(i for i,(a,b) in enumerate(zip(s,t)) if a!=b)
    tilt=row['item']['tilt']
    sim,context,_=setup(root,'sham-'+case['variant'],float(tilt),reuse=False,occluded=False)
    if context!=row['context']:raise ValueError('different brain or physical preparation')
    c=sim.pilot.circuit
    step=sim.neural_ticks
    begin=round(PARENT_S/DT_S)
    aff={b for _,b,_ in VP2}
    selected=set(PPL)|set(MOTOR_BODIES)|aff
    events=[]
    def step_arm(flag):
        err=_error_rad(sim.plant.pitch_rad,0.)
        k=len(c.journal)
        v,obs=sim.advance(induction=False,temperature_c=WARM if flag=='1' else BASE)
        events.extend(c.journal[k:])
        return [err,obs.right_knee_opening_rad,v.applied[1],sim.plant.pitch_rad]
    while c.tick<begin:step_arm('0')
    events.clear()
    shared=[step_arm(b) for b in s[:first]]
    cp=sim.checkpoint()
    prefix=list(events)
    results={}
    for label,commands in [('contingent',s),('yoked',t)]:
        if label=='yoked':
            sim.restore(cp)
            events[:]=prefix
        traces=shared+[step_arm(b) for b in commands[first:]]
        subset=[[int(tick),int(b)] for tick,b in events if b in selected]
        if label=='contingent' and (subset!=ref['events'] or [x[0] for x in traces]!=ref['errors']):
            raise ArithmeticError('own trajectory not reproduced')
        results[label]=(traces,list(events))
    # Thresholds that reproduce donor commands on the recipient must satisfy
    # h >= err whenever OFF and h < err whenever ON.
    errs=[x[0] for x in results['yoked'][0]]
    low=max([case['left']]+[e for e,bit in zip(errs,t) if bit=='0'])
    high=min([case['right']]+[e for e,bit in zip(errs,t) if bit=='1'])
    conflict=[low,high] if low<high else None
    info=dict(context=context,support=case,tilt=tilt,donor=donor[0]['item']['tilt'],first_tick=cp.body.tick,
              commands=[s,t],yoke_follows_own_threshold=conflict,mode='induction-off',
              dose_s=s.count('1')*sim.plant.dt)
    print('EXCHANGE',tilt,s,t,info['dose_s'],cp.body.tick,conflict)
    types=read_table(root/'nodes.feather',columns=['bodyId','type']).to_pydict()
    kinds={int(i):k or '' for i,k in zip(types['bodyId'],types['type'])}
    groups={'arista':aff,'leg':set(MOTOR_BODIES)}
    groups.update({str(b):{b} for b in PPL})
    for cls in ('KCg','MBON01','KC','MBON'):
        groups[cls]={b for b,k in kinds.items() if k.startswith(cls)}
    info['comparison']={}
    arrays={}
    for label,(trace,ev) in results.items():
        arrays[label+'_events']=np.asarray(ev,np.int64).reshape(-1,2)
        arrays[label+'_body']=np.array(trace)
    delta=arrays['contingent_body']-arrays['yoked_body']
    info['peak_abs_difference']=np.max(abs(delta),axis=0).tolist()
    print('MOTION',tilt,info['peak_abs_difference'])
    for name,ids in groups.items():
        raster=[[e for e in ev if e[1] in ids] for _,ev in results.values()]
        diff=sorted(set(raster[0])^set(raster[1]))
        stats=dict(n_ids=len(ids),counts=[len(v) for v in raster],first=diff[0] if diff else None,
                   different_events=len(diff))
        info['comparison'][name]=stats
        print('EFFECT',tilt,name,stats)
    folder=Path('vertical')
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'exchange.npz',**arrays)
    (folder/'exchange.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    tasks=list(assignments())
    if sys.argv[1]=='make':
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('jobs='+json.dumps(list(range(len(tasks)))),file=f)
    else:
        run(*tasks[int(sys.argv[1])])
