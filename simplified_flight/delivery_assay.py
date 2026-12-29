"""Isolate one delayed point transfer in the current full-graph consumer.

The parent supplies emission IDs and an observed duty fraction. The
artificial threshold preparation is a routing test only. No training,
feedback, ocular simulation or performance claim for a full episode.
"""
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .delivery_choice import PairedTiming, csc_sizes, decide
from .live_signed_point import LivePoint, Topology, DELAY, REST, THRESHOLD, A, B
from .pitch_crossed import SUSTAINED, GRAPH_ID, read_archive
from .pitch_response import assign
from .point_frontier import chemistry
from .retinal_vertical import published


def check_decision_math():
    # Algebra fixture: two independent equipresent records. One unit of
    # observation cost vs an opportunity loss of two. No flight prior.
    from .decisions import Decisions
    def offer(price):
        return Decisions([('a',{'keep':0,'switch':4},{'read':('A',price)}),
                          ('b',{'keep':4,'switch':0},{'read':('B',price)})])
    d=offer(1)
    rule=d.choose()
    if (rule.next_observation!='read' or rule.risk!=2 or rule.risk_after!=1 or
        d.condition('read','B').choose().action!='switch' or
        offer(2).choose().next_observation is not None or
        d.condition('read','unseen').choose().action is not None):
        raise ArithmeticError('value of information or posterior update')


def data():
    with read_archive(SUSTAINED) as z:
        meta=json.loads(z.read('sustained_manifest.json'))
        # Deterministic input order, independent of angle and measured performance.
        folder=sorted(meta['members'])[0]
        info=json.loads(z.read(folder+'/live.json'))
        if info['graph']!=GRAPH_ID:
            raise ValueError('different graph')
        with np.load(BytesIO(z.read(folder+'/live.npz')),allow_pickle=False) as archive:
            events=archive['events']
    return folder,info['end_tick'],events


def run():
    check_decision_math()
    folder,duration,events=data()
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,vision,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    top=Topology(a,paths,vision,labels)
    graph=top.delivery_graph
    csr=graph.csr
    t0=np.unique(events[:,0],return_counts=True)
    # Need at least two active emitters with a common nonzero target.
    # Find the earliest such pair without using future outcomes for selection.
    for observed_t in t0[0][t0[1]>=2]:
        ids=np.array(sorted(a.lookup[int(b)] for b in events[events[:,0]==observed_t,1]),np.intp)
        active=ids[units[ids]!=0]
        if len(active)<2:
            continue
        mask=np.zeros(len(a.ids),bool)
        mask[active]=True
        edges=np.flatnonzero(mask[csr.indices] & (csr.data!=0))
        dest=np.searchsorted(csr.indptr,edges,side='right')-1
        match=np.unique(dest[1:][dest[:-1]==dest[1:]])
        match=np.setdiff1d(match,ids)
        if len(match):
            break
    else:
        raise ArithmeticError('no simultaneous arrivals')
    node=int(match[0])
    obs=np.append(ids,node)
    c=LivePoint(top,units,obs)
    # The archived slot is deliberately re-created at tick 0 for an
    # otherwise resting state. No other history is assumed reproducible.
    c.v[ids]=REST+(THRESHOLD-REST)*2/A
    blank=np.broadcast_to(np.zeros(len(a.ids),dtype=np.float64),(DELAY,len(a.ids)))
    start=perf_counter_ns()
    c.advance(0,blank,induction=0,observe_nodes=obs)
    pre=perf_counter_ns()-start
    state=c.checkpoint()
    assert np.array_equal(state.pending[0],ids) and graph.columns is None
    def one():
        begin=perf_counter_ns()
        emitted=c.advance(DELAY,blank[:1],induction=0,observe_nodes=obs)['spikes']
        return perf_counter_ns()-begin,emitted,c.checkpoint()
    c.delivery.chosen='incoming'
    pull,sp1,ref=one()
    contributions=[]
    expected=0.
    for k in range(int(csr.indptr[node]),int(csr.indptr[node+1])):
        src=csr.indices[k]
        if mask[src] and csr.data[k]:
            value=float(csr.data[k])*float(units[src])
            expected+=value
            contributions.append(value)
    expected+=B*float(state.g[node])
    if len(contributions)<2 or ref.g[node]!=expected or not np.any(ref.g):
        raise ArithmeticError(('independent weighted sum',expected,ref.g[node]))
    c.restore(state)
    c.plan_delivery(DELAY+1)
    paid,sp2,alt=one()
    report=c.delivery.report()
    if c.delivery.chosen!='outgoing':
        raise RuntimeError('no room for the alternate layout on this worker')
    push=paid-report['selection_including_build_ns']
    def same(first,last):
        return (first.dtype==last.dtype and first.shape==last.shape and
                first.tobytes()==last.tobytes())
    if ref.tick!=alt.tick or not all(same(x,y) for x,y in zip(
            [ref.v,ref.g,ref.ready,sp1,*ref.pending],
            [alt.v,alt.g,alt.ready,sp2,*alt.pending],strict=True)):
        raise ArithmeticError('recurrent state, event or slot mismatch')
    # Planner and timer overhead is measured separately from the conversion.
    overhead=report['selection_including_build_ns']-report['build_ns']
    row=PairedTiming(folder,c.delivery.context,report['build_ns'],pull,push,pull,
        int(len(t0[0])),int(duration),overhead)
    # Prospective illustration from this one exposure. Never install this
    # selected collision sample as a general live timing distribution.
    estimates={}
    for title,h in [('single_slot',1),('same_duration',duration)]:
        choice,_=decide([row],1,max(0,h-DELAY))
        estimates[title]=dict(best=choice.action,expected_active_time_ns=float(choice.risk),
                              probe=choice.next_observation)
    # Consume the paired measurement through the real entry point.
    # The outgoing storage already exists, so its build cost is sunk.
    c.restore(state)
    c.plan_delivery(DELAY+1,measurements=[row])
    auto_ns,sp3,auto=one()
    if not same(ref.g,auto.g) or not same(sp1,sp3) or c.delivery.choices[-1]['observations']!=1:
        raise ArithmeticError('auto path did not use the available row')
    out=dict(graph=GRAPH_ID,slot=int(observed_t),frontier=len(ids),active_edges=len(edges),
        target=int(a.ids[node]),contributions=contributions,current=expected,timing=asdict(row),
        compiled_prefix_ns=pre,paid_outgoing_call_ns=paid,paid_auto_call_ns=auto_ns,
        memory_bytes=csc_sizes(csr),estimates=estimates,decisions=c.delivery.report(),
        current_and_queues_byte_equal=True,scope='one controlled slot with point projection')
    print('DELIVERY',json.dumps(out,allow_nan=False),flush=True)
    Path('delivery.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
