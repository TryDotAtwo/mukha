"""Join the timing screens on the same body IDs, never on aggregate counts."""
import json
import sys
from zipfile import ZipFile


def main(archive):
    with ZipFile(archive) as z:
        transfer=json.loads(z.read('transfer/transfer.json'))
        amine=json.loads(z.read('amines/amines.json'))
        terminals=json.loads(z.read('terminals/terminals.json'))
        for y,r in transfer.items():
            same=set.intersection(*[set(s[y]['after']) for s in amine['trials'].values()])
            direction=set(map(int,r['tilt']))
            threshold=set(int(x) for t,v in r['crossings'].items() for x in v)
            print('SAME_CELL',y,len(same),len(same&direction),len(same&direction&threshold))
            for x in sorted(same):
                sources={}
                for b,e,n,nt in amine['links'][str(x)]:
                    hits=[]
                    for k,j in amine['trials'].items():
                        times=[]
                        for arm in ('contingent','yoked'):
                            ev=terminals['rows'][k+'_'+arm]['events']
                            if ev.get(str(x)):
                                times.extend(t for t in ev.get(y,[]) if t>min(ev[str(x)]))
                        u,v=[set(j[a].get(str(b),[])) for a in ('contingent','yoked')]
                        if times and any(t>min(times) for t in u^v):hits.append(k)
                    if set(hits)==set(amine['trials']):sources[b]=[amine['annotations'][str(b)],n]
                can=[t for t,v in r['crossings'].items() if str(x) in v]
                print('OVERLAP',y,x,terminals['annotations'][str(x)],x in direction,len(can),sources)
        for name in z.namelist():
            if name.startswith('grip-') and name.endswith('.json'):
                q=json.loads(z.read(name))['grip']
                print('HOLD',name,q['wait']['outside'],q['wait']['max_gap_mm'],q['delta'],q['active_difference'])


if __name__=='__main__':main(sys.argv[1])
