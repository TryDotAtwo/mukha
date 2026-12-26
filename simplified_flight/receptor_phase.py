"""Test dependence on coincident afferent onset without changing the current."""
import json
from pathlib import Path
import sys
import math
import numpy as np

from .flight_reinforcement import VP2
from .pitch_session import setup,BASE,DT_S
from .rocket_session import segment
from .thermal_escape_replay import REST,THRESHOLD,REFRACTORY,A,DELAY


def phases(sim,arrangement):
    c=sim.pilot.circuit
    if c.tick!=0:raise ValueError('initial-state intervention only')
    bridge=sim.pilot.thermal
    ids,kicks=bridge.project(0,BASE,1)
    hz=bridge.target_hz(BASE)
    sides=sorted({s for _,_,s in VP2})
    expected={}
    for j,side in enumerate(sides):
        # One turn per cell, an equal slot per same-side source, and one
        # equal subdivision per antenna. Mirror the full assignments in a
        # second arm. The aligned control shares its per-side centre.
        members=[k for k,(_,_,s) in enumerate(VP2) if s==side]
        if arrangement=='reverse':members=members[::-1]
        n=len(members)
        for i,k in enumerate(members):
            period=round(1/(hz[k]*DT_S))
            supported=period-REFRACTORY
            offset=(j+.5)/len(sides)-.5
            centre=(supported+1)/2+offset*period/n
            first=round(centre+((i+.5-n/2)*period/n if arrangement!='aligned' else 0.))
            if not 0<first<=supported or period-first<DELAY:
                raise ValueError('phase cannot be represented at rest with empty delay queues')
            age=supported-first
            v=REST
            for _ in range(age):
                v=REST+A*(v-REST)+kicks[k]
            row=int(ids[k])
            c.v[row]=v
            # Independent threshold read with no other synaptic input.
            for tick in range(first+1):
                v=REST+A*(v-REST)
                if v>THRESHOLD:break
                v+=kicks[k]
            if tick!=first or v<=THRESHOLD:raise ArithmeticError('incorrect isolated phase')
            expected[int(c.topology.ids[row])]=first
    return expected


def run(chem):
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    sim,context,_=setup(Path('resources'),'sham-'+chem,0.,reuse=False,occluded=False,ground=True)
    reference=sim.checkpoint()
    mapping=sim.pilot.projector.mapper
    # Historical snapshots saved the baseline's identity. Persist the actual
    # reusable optical state for recovery when numerical backends differ.
    a=dict(identity=np.array(mapping.identity),vision=np.array(mapping._vision.identity),
           indices=mapping._indices,baseline=mapping._baseline)
    for k,reader in enumerate(mapping._vision._samplers):
        for key in ('rows','columns','weights'):
            a[f'{k}_{key}']=getattr(reader,key)
    np.savez_compressed(out/'projection.npz',**a)
    print('ADAPTATION',mapping.identity,mapping._vision.identity,flush=True)
    profiles={}
    for policy in ('aligned','spread','reverse'):
        sim.restore(reference)
        expectation=phases(sim,policy)
        path=out/(policy+'.npz')
        r=segment(sim,'sham',round(.350/DT_S),path)
        counts={}
        for tick,b in sim.pilot.circuit.journal:
            if b in expectation:counts.setdefault(b,[]).append(tick)
        realized={b:x[0] for b,x in counts.items()}
        profiles[policy]=dict(predicted_first=expectation,actual=counts,flight=r)
        print('ONSET',chem,policy,expectation,realized,sum(map(len,counts.values())),
              r['motor_counts'],r['thrust_N'],r['airborne_steps'],flush=True)
    (out/'phases.json').write_text(json.dumps(dict(context=context,profiles=profiles),
                                             indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(sys.argv[1])
