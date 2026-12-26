"""Test dependence on new point spikes under zero external drive."""
import json
from pathlib import Path
import sys
import numpy as np

from .mission import START_CUE_S
from .pitch_session import setup,restore,PPL
from .rocket_session import segment
from .thermal_access import NONREFRACTORY_ID
from .flight_reinforcement import VP2
from .thermal_escape_replay import DELAY,REFRACTORY


class NoNewPointReleases:
    def replace(self,tick,slot,count):
        return 0


def run(chem):
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    prefix=Path('parent')
    p=json.loads((prefix/'display.json').read_text())
    sim,context,_=setup(Path('resources'),'sham-'+chem,0.,reuse=False,occluded=False,ground=True,
                        throttle_damping='critical',display_start=START_CUE_S)
    reference=sim.pilot.projector.mapper.identity
    restore(sim,context,prefix/'pad.npz')
    if context!=p['context']:raise ValueError('different start')
    c=sim.pilot.circuit
    start=c.tick
    end=p['arms']['dark']['flight']['end']
    if start!=p['wait']['end'] or start%sim.eye_ticks:raise ValueError('different decision time')
    sim.pilot.thermal=None
    sim.pilot.projector.occluded=True
    initial=sim.checkpoint()
    print('RESUMED',start,reference==context['vision'],sum(len(row) for row in initial.pilot.circuit.pending))
    summary=dict(start_context=context,first=start,end=end,arms={})
    groups=sim.pilot.groups
    def compare(label,ev):
        late=ev[ev[:,0]>=end-sim.eye_ticks]
        bodies=late[:,1]
        count=lambda arr,cells:int(np.count_nonzero(np.isin(arr,cells)))
        values=dict(events=len(ev),last=int(ev[-1,0]) if len(ev) else None,
                motor=[count(ev[:,1],g) for g in groups],late=len(late),late_cells=len(np.unique(bodies)),
                late_motor=[count(bodies,g) for g in groups],late_ppl=[count(bodies,[b]) for b in PPL],
                late_vp2=count(bodies,[b for _,b,_ in VP2]),
                exception=count(ev[:,1],[NONREFRACTORY_ID]),descending=count(ev[:,1],[10045]))
        summary['arms'][label]=values
        print('COAST',chem,label,values,flush=True)
    with np.load(prefix/'dark.npz') as z:compare('reference',z['events'])
    for arm in ('no_drive','no_new_point'):
        if arm=='no_new_point':
            sim.restore(initial)
            c.transmission=NoNewPointReleases()
        path=out/(arm+'.npz')
        segment(sim,'sham',end,path)
        if np.any(sim.pilot._drive) or any(np.any(x) for x in sim.pilot.projector.drives):
            raise ValueError('unexpected sensory drive')
        with np.load(path) as z:
            compare(arm,z['events'])
            if arm=='no_drive':a=z['events']
            else:
                b=z['events']
                # No new point delivery before DELAY ticks. Delivery first
                # changes g after testing v, then voltage at the next tick.
                if not np.array_equal(a[a[:,0]<=start+DELAY],b[b[:,0]<=start+DELAY]):
                    raise ArithmeticError('point intervention before delivery')
    (out/'coast.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(sys.argv[1])
