"""Test stimulus access to induction and action under an optimistic point bound."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .flight_reinforcement import VP2
from .resident_pilot import MOTOR_BODIES, RIGHT_KNEE_AFFERENT_BODY
from .retinal_vertical import GRAPH_ID, published
from .thermal_escape_replay import NODES, RIGHT_EDGES
from .thermal_recruitment_boundary import GAP, REFRACTORY, UNIT, peak
from .thermal_relay_bound import NONREFRACTORY_ROW, TARGETS
from .threshold_graph import ThresholdGraph


# Readouts are fixed by the current operating lesson, never used to select
# a graph algorithm or weights. See learning_evidence and resident_thermal_tibia_check.
PPL=(11900,11327)
MOTOR_ROUTE=(10274,800549,10045)
NONREFRACTORY_ID=12569


def cases(anat):
    thermal={int(x) for _,x,_ in VP2}
    if thermal!={int(b) for b,k in anat.kind.items() if k=='TRN_VP2'}:
        raise ValueError('VP2 source selection differs from the graph')
    visual={int(b) for b,k in anat.kind.items() if k=='DNp22'}
    if not visual:
        raise ValueError('no DNp22 labels')
    body=visual|{RIGHT_KNEE_AFFERENT_BODY}
    return {'warm':thermal,'postulated_view_and_leg':body,'combined':thermal|body}


def evaluate(graph,anat,selected,endpoints,cut,kappa):
    seeds=sorted(anat.lookup[x] for x in selected)
    targets=sorted(anat.lookup[x] for x in endpoints)
    score,history=graph.critical(seeds,cut)
    active=score>=cut
    if np.any(score[targets]<0):
        raise ValueError('unfinished target bound')
    # Evaluate the boundary on the incoming CSR, independently of how
    # the solver chose to propagate it. No spike trial or parameter sweep.
    def incoming(v,mask):
        lo,hi=graph.p[v:v+2]
        src=graph.i[lo:hi]
        pick=mask[src]
        return sum(int(x)*int(graph.units[j]) for j,x in
                   zip(src[pick],graph.w[lo:hi][pick],strict=True))
    # Independently certify the primary no-access cut on every excluded
    # neuron from its incoming rows. The first excluded spike would need
    # at least cut units from already reached bodies.
    if not active.all():
        if graph.wide:
            outmost=max(incoming(v,active) for v in np.flatnonzero(~active))
        else:
            from scipy.sparse import csr_matrix
            csr=csr_matrix((graph.w,graph.i,graph.p),shape=(graph.n,graph.n),copy=False)
            supports=csr@(graph.units*active)
            outmost=int(supports[~active].max())
        if outmost>=cut or (not history and seeds) or (history and history[0][2]!=outmost):
            raise ValueError(('invalid excluded set',outmost,cut))
    rows={}
    for body in sorted(endpoints):
        idx=anat.lookup[body]
        bound=int(score[idx])
        m=incoming(idx,active)
        if not active[idx] and m>=cut:
            raise ValueError(('closure missed a target',int(body),m,cut))
        strict=incoming(idx,score>bound)
        if bound<cut and strict>bound:
            raise ValueError(('incorrect activation cut',int(body),strict,bound))
        rows[body]=dict(family=anat.kind[body],from_rest_eligible=bool(active[idx]),
                        saturated_support_units=m,critical_units_clipped=bound,
                        missing_voltage_infimum_mv=max(0.,GAP-kappa*bound),
                        seeded=bool(body in selected))
    reached=np.flatnonzero(active)
    return dict(seeds=sorted(selected),count_including_seeds=len(reached),
                families=sorted(Counter(str(anat.kind[int(anat.ids[i])]) for i in reached).items()),
                reached_bodies=sorted(int(anat.ids[i]) for i in reached),
                first_excluded_cap_mv=(history[0][2]*kappa if history else None),
                cuts=history,targets=rows),score


def run(root,output):
    anatomy,_,_,_=published(root)
    profile=peak(1,REFRACTORY)
    kappa=profile['peak_mv_above_rest']
    cut=int(GAP//kappa)+1
    if not (kappa*(cut-1)<GAP<kappa*cut):
        raise ArithmeticError('threshold ambiguity')
    units=np.ones(len(anatomy.ids),dtype=np.int64)
    if anatomy.ids[NONREFRACTORY_ROW]!=NONREFRACTORY_ID:
        raise ValueError('nonrefractory sensory row differs')
    # Any binary event train can be partitioned by tick modulo R into
    # R trains with separation at least R ticks, even without refractoriness.
    units[NONREFRACTORY_ROW]=REFRACTORY
    graph=ThresholdGraph(anatomy.ptr,anatomy.src,anatomy.weights,units)
    endpoint=set(TARGETS)|set(NODES)|{int(y) for _,y,_,_ in RIGHT_EDGES}|set(PPL)|set(MOTOR_BODIES)|set(MOTOR_ROUTE)
    profile.update(gap_mv=GAP,unit=UNIT,ceiling_units=cut,exception=NONREFRACTORY_ID,
                   eligibility='optimistic point only, all full contacts, signs relaxed',
                   history_schema=['threshold','eligible_count','largest_excluded_support'])
    selection=cases(anatomy)
    results={}
    scores={}
    for key,source in selection.items():
        record,score=evaluate(graph,anatomy,source,endpoint,cut,kappa)
        results[key]=record
        scores[key]=score
        print('THERMAL_CLOSURE',key,record['count_including_seeds'],
              record['first_excluded_cap_mv'],json.dumps(record['reached_bodies'][:len(source)+len(endpoint)]))
        for body,v in record['targets'].items():
            print('THERMAL_LIMIT',key,body,v['family'],v['critical_units_clipped'],
                  v['missing_voltage_infimum_mv'],v['saturated_support_units'])
    for left,s in selection.items():
        for right,t in selection.items():
            if s<t and any(scores[left][anatomy.lookup[b]]>scores[right][anatomy.lookup[b]] for b in endpoint):
                raise ValueError('source monotonicity violated')
    report=dict(graph=GRAPH_ID,objects=len(anatomy.ids),pairs=len(anatomy.src),
                profile=profile,layout=graph.layout,estimated_workspace_bytes=graph.estimate,
                available_bytes=graph.budget,results=results,simulation=False)
    output.mkdir(exist_ok=True)
    (output/'thermal_access.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'critical_units.npz',ids=anatomy.ids,**scores)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
