"""Which retinal inputs have a live continuous path in the relay profile?"""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

from .flight_vision import FlightVision
from .live_signed_point import Topology
from .point_frontier import chemistry
from .retinal_vertical import GRAPH_ID,published


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    a,_,paths,_=published(root)
    _,labels,lock=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    graph=Topology(a,paths,vision,labels,on_path='relay')
    with (root/'status.csv').open(newline='') as f:
        traced={int(r['r16_graph_index']) for r in csv.DictReader(f)}
    registered=set(map(int,vision.indices[vision.registered_mask()]))
    eligible=set(map(int,vision.indices))
    if not registered<=eligible<=traced:raise ValueError('non-nested masks')
    source=min(registered,key=lambda i:a.ids[i])
    is_r=np.zeros(len(a.ids),bool)
    is_r[list(traced)]=True
    def family(i):
        return a.kind[int(a.ids[i])] or '(untyped)'
    def label(i):
        return family(i),str(labels[i])
    src,dst=np.concatenate([o[0] for o in graph.operators]),np.concatenate([o[1] for o in graph.operators])
    connected=csr_matrix((np.ones(len(src),bool),(src,dst)),shape=(len(a.ids),len(a.ids)))
    if connected.nnz!=graph.owned:raise ValueError('operator overlap')
    # Only paths of positive length count, even for the reached input set.
    def reach(inputs):
        frontier=np.fromiter(inputs,np.intp)
        visited=set()
        while len(frontier):
            fresh=set(map(int,connected[frontier].indices))-visited
            visited.update(fresh)
            frontier=np.fromiter(fresh,np.intp)
        return visited
    live=reach(registered)
    origin=reach([source])
    sending=np.flatnonzero(is_r[a.src])
    dest=np.searchsorted(a.ptr,sending,side='right')-1
    direct=defaultdict(dict)
    lit=defaultdict(set)
    for edge,j in zip(sending,dest,strict=True):
        i=int(a.src[edge])
        direct[i][int(j)]=int(a.weights[edge])
        if i in registered:lit[int(j)].add(i)
    owned={(int(x),int(y)) for x,y in zip(src,dst,strict=True) if is_r[x] or is_r[y]}
    print('REACH',len(traced),len(eligible),len(registered),len(live),len(registered&live),
          len(origin),source in origin,flush=True)

    def aggregate(cells):
        incoming=defaultdict(list)
        outgoing=defaultdict(list)
        hist=Counter()
        for j in cells:
            for i in direct[j]:
                outgoing[label(i)].append((j,i,direct[j][i],(j,i) in owned))
            deg=0
            for b,edge,contacts in a.inputs(int(a.ids[j])):
                i=a.lookup[b]
                incoming[label(i)].append((j,i,contacts,(i,j) in owned))
                deg+=1
            hist[deg]+=1
        def details(rows,back):
            records=[]
            for (kind,nt),edges in rows.items():
                reciprocal=[(j,i,n,g) for j,i,n,g in edges if i in direct[j]] if back else []
                entry=dict(kind=kind,transmitter=nt,pairs=len(edges),
                       contacts=sum(n for _,_,n,_ in edges),receptors=len({j for j,_,_,_ in edges}),
                       partners=len({i for _,i,_,_ in edges}),continuous=sum(c for j,i,n,c in edges),
                       continuous_contacts=sum(n for j,i,n,c in edges if c))
                if back:
                    entry.update(exact_reciprocal=len(reciprocal),
                        exact_reciprocal_receptors=len({j for j,_,_,_ in reciprocal}),
                        reciprocal_return_contacts=sum(n for _,_,n,_ in reciprocal),
                        exact_inward_and_outward_continuous=sum(c and (j,i) in owned for j,i,n,c in reciprocal),
                        partner_reached_by_graded_pairs=sum(i in live for j,i,n,c in edges),
                        via_any_registered_two_hops=sum(bool(lit[i]) for j,i,n,c in edges),
                        partner_reached_from_direct_graded_pair=sum(any((k,i) in owned for k in lit[i])
                                                               for j,i,n,c in edges))
                records.append(entry)
            return sorted(records,key=lambda x:(-x['contacts'],x['kind'],x['transmitter']))
        inc=details(incoming,True)
        send=details(outgoing,False)
        totals={key:sum(e[key] for e in inc) for key in ('pairs','contacts','continuous','continuous_contacts',
                   'exact_reciprocal','exact_inward_and_outward_continuous')}
        totals['receptors_with_input']=len(cells)-hist[0]
        totals['at_least_one_reciprocal']=len({j for edges in incoming.values() for j,i,n,g in edges if i in direct[j]})
        return dict(size=len(cells),incoming=inc,outgoing=send,totals=totals,indegree=dict(sorted(hist.items())))

    groups={'traced':traced,'registered':registered,'previous_single':{source}}
    result={name:aggregate(rows) for name,rows in groups.items()}
    for name,data in result.items():
        print('INCOMING',name,data['size'],data['totals'],flush=True)
        print('TOP_INPUTS',name,[(r['kind'],r['transmitter'],r['pairs'],r['contacts'],r['receptors'],
              r['exact_reciprocal'],r['partner_reached_by_graded_pairs']) for r in data['incoming'][:10]],flush=True)
        print('TOP_OUTPUTS',name,[(r['kind'],r['pairs'],r['contacts'],r['continuous'])
              for r in data['outgoing'][:10]],flush=True)
    info=dict(graph=GRAPH_ID,nodes=len(a.ids),pairs=len(a.weights),graded=graph.owned,
              profile='relay',chemistry=lock,vision=vision.identity,eligible=len(eligible),
              reach_from_any_registered=len(live),registered_reached=len(live&registered),
              single_body=int(a.ids[source]),single_positive_length_return=source in origin,
              groups=result,signs_inferred_from_contacts=False,biological_acceptance=False)
    (out/'afferents.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
