"""Can any single right VP2 spike launch the burst on these rows?"""
import json
from pathlib import Path
import sys

from .antenna_ambient import anatomy,simulate,schedules,bind,records,GRAPH,DT_MS


def run(root,graph,mapping):
    a=anatomy(graph)
    data=records(root,json.loads(Path('tools/publish/local_session_20261229.json').read_text()))
    result=dict(graph=GRAPH,dt_ms=DT_MS,scope='one afferent spike with no exterior',
                full_graph_intervention=False)
    for mode,row in data.items():
        times=schedules(a,row)
        assembly=bind(a.incoming,mapping) if mode=='spatial' else None
        sources=set(a.groups['TRN_VP2'])
        first,orig=next((t,sources.intersection(x)) for t,(x,_) in enumerate(times)
                        if sources.intersection(x))
        result[mode]={}
        for i in sorted(orig):
            out=simulate(a,mode,row,times,assembly,True,False,vp2='first',singleton=i)
            if out['first_VP2_emission']!=first:
                raise ArithmeticError('timing changed')
            trains=out['VP2_and_PPL101']
            result[mode][int(a.ids[i])]=dict(only_input_tick=first,
                recorded_non_VP2_spikes=out['spike_count']-sum(
                    len(trains[int(a.ids[q])]) for q in sources),
                teacher_trains={int(a.ids[y]):trains[int(a.ids[y])] for y in a.groups['PPL101']},
                active_groups={k:v for k,v in out['groups'].items() if v['active'] and k!='TRN_VP2'})
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
