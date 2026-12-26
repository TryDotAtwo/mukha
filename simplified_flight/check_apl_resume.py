"""Fresh restore at the active cut; independent routing and sparse solve."""
import json
from pathlib import Path
import numpy as np

from .apl_cable import PA_PER_UNIT,RELEASE_SPAN_MV
from .apl_feedback import RELEASE
from .pitch_session import setup,restore,segment
from .pitch_snapshot import compare,save
from .thermal_escape_replay import DT_MS,B,DELAY
from remote_work.hige_order_20261106.apl_morphology_cable import SparseStepper


def check(name,actual,expected):
    ok=np.isfinite(actual)&np.isfinite(expected)&(abs(actual-expected)<=1e-8+1e-10*abs(expected))
    if not ok.all():
        j=int(np.flatnonzero(~ok)[0])
        raise ArithmeticError((name,j,float(expected[j]),float(actual[j])))
    return float(np.max(abs(actual-expected)))


def run():
    first=Path('vertical')
    info=json.loads((first/'session.json').read_text())
    parent=json.loads(Path('reference/live.json').read_text())
    cfg=info['context']
    arm=cfg['condition'].split('-',1)[0]
    sim,ctx,monitor=setup(Path('resources'),cfg['condition'],cfg['tilt_deg'],reuse=True,
                           occluded=cfg['occluded'],apl_map=Path('parent/apl.npz'))
    restore(sim,ctx,first/'checkpoint.npz')
    c=sim.pilot.circuit
    x=c.feedback
    boundary,trees=c.topology.apl
    checkpoint=dict(tick=c.tick,point=int(c.count.sum()),local=[int(np.count_nonzero(s[2])) for s in x.state])
    print('ACTIVE_CUT',checkpoint,flush=True)
    if not checkpoint['point'] or not all(checkpoint['local']):raise ValueError('inactive restore')
    with np.load(first/'prefix.npz') as f,np.load('reference/trace.npz') as ref:
        if (parent['end']!=c.tick or parent['context']['condition']!=cfg['condition'] or
            parent['context']['tilt_deg']!=cfg['tilt_deg'] or parent['context']['occluded']!=cfg['occluded']):
            raise ValueError('wrong point reference')
        apl=c.topology.ids[x.indices]
        point=ref['events'];spatial=f['events']
        point_apl=point[np.isin(point[:,1],apl)]
        if not len(point_apl) or np.isin(spatial[:,1],apl).any():raise ValueError('APL intervention inactive')
        diff=sorted(set(map(tuple,point.tolist()))^set(map(tuple,spatial.tolist())))
        nonapl=[(t,b) for t,b in diff if b not in apl]
        changes=dict(old_apl=len(point_apl),first_old=int(point_apl[0,0]),new_apl=0,
                     point=len(point),spatial=len(spatial),non_apl_event_difference=len(nonapl),
                     first_non_apl=nonapl[0] if nonapl else None)
        print('CHANGE',changes,flush=True)
    # Intercept the first suffix tick only. Compare the actual owner, not a
    # second solo copy. The reference uses the archived Boundary implementation
    # and a sparse matrix LU solve. Both retain all internal contacts.
    advance=x.advance
    metrics={}
    def first_step(t,arrived,inbox):
        selected=np.zeros(len(c.v))
        selected[arrived]=1.
        v={i:row[0].copy() for i,row in zip(x.cells,x.state,strict=True)}
        local={i:row[2][t%DELAY].copy() for i,row in zip(x.cells,x.state,strict=True)}
        weights=c.units[boundary.edge_pre]*boundary.edge_count
        targets,mem=boundary.route(selected,local,weights)
        old=inbox.copy()
        sampled=boundary.sample(v)
        syn={i:row[1].copy() for i,row in zip(x.cells,x.state,strict=True)}
        advance(t,arrived,inbox)
        metrics['ordinary_targets']=int(np.count_nonzero(targets))
        metrics['incoming_compartments']=sum(int(np.count_nonzero(k)) for k in mem.values())
        if not metrics['ordinary_targets'] or not metrics['incoming_compartments']:
            raise ValueError('insensitive first tick')
        metrics['point_max_error']=check('outgoing',inbox,old+targets)
        for i,group in zip(x.cells,x.state,strict=True):
            tree=trees[i]
            r=SparseStepper(tree.parent,tree.axial,tree.cap_pf,tree.leak_ns,DT_MS)
            expected=r.step(v[i],syn[i]*PA_PER_UNIT)
            vv,g,q=group
            metrics[int(c.topology.ids[i])]=dict(peak_depolarization_mv=float(vv.max()),
                minimum_deviation_mv=float(vv.min()),voltage_max_error=check('voltage',vv,expected),
                synapse_max_error=check('synapse',g,B*syn[i]+mem[i]),
                emission_max_error=check('emission',q[t%DELAY],
                                        np.clip(sampled[i]/RELEASE_SPAN_MV,0.,1.)*RELEASE))
        x.advance=advance
    x.advance=first_step
    probe=Path('restart')
    probe.mkdir(exist_ok=True)
    segment(sim,arm,info['segment']['end'],monitor,probe/'suffix.npz')
    save(probe/'end.npz',ctx,sim.checkpoint(),mapper=sim.pilot.projector.mapper)
    trace_count=compare(probe/'suffix.npz',first/'trace.npz')
    state_count=compare(probe/'end.npz',first/'end.npz')
    print('INDEPENDENT',metrics)
    print('RESTORE',trace_count,state_count,c.tick)
    (first/'comparison.json').write_text(json.dumps(dict(checkpoint=checkpoint,spikes=changes,check=metrics,
        trace_fields=trace_count,state_fields=state_count,byte_identical=True,physiological_validation=False),
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
