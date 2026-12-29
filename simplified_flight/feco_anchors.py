"""Cross-specimen ordinal comparison at matched intrinsic neurons. No retyping."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from sys import argv

from pyarrow.feather import read_table

from .vs_visual_population import Anatomy, GRAPH_ID

NECK = '2d6598b55e690dbe5433f18311b8c74b1707d4044b22670fc41ce2fd87c3f9a7'
ORDER = {'claw':(('claw_ext','claw_flx'),('SNpp51','SNpp50')),
         'hook':(('hook_ext','hook_flx'),('SNpp39','SNpp41'))}


def read(path, digest, sep=','):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('different table '+path.name)
    return list(csv.DictReader(raw.decode('utf-8-sig').splitlines(),delimiter=sep))


def fanc_tables(source):
    manifest = json.loads(Path('reports/feco_reference_sources.json').read_text())
    def table(name):
        sha = manifest['files']['synapse_tables/'+name+'.csv']['sha256']
        rows = [x for x in read(source/(name+'.csv'),sha) if x['valid']=='t']
        if len(rows)!=len({x['id'] for x in rows}):
            raise ValueError('duplicated author row')
        return rows
    sensory = {}
    for r in table('feco_annotation_table'):
        root = r['pt_root_id']
        if root in sensory:
            raise ValueError('ambiguous FeCO root')
        if r['classification_system']=='T1L':
            sensory[root] = r['cell_type']
    f = {}
    for role,fr,to in (('downstream','pre','post'),('upstream','post','pre')):
        links = defaultdict(Counter)
        for r in table('feco_'+role+'_connections'):
            i = r[fr+'_pt_root_id']
            if i in sensory:
                links[r[to+'_pt_root_id']][sensory[i]] += 1
        f[role] = links
    anchors = read(source/'match.tsv',NECK,'\t')
    return f, Counter(sensory.values()), anchors, manifest['commit']


def correspondence(nodes, anchors):
    """Keep incompatible and many-to-one IDs out of the individual comparison."""
    reasons = Counter()
    exact = {}
    fanc_by_type, male_by_type = defaultdict(list), defaultdict(list)
    by_id = defaultdict(list)
    counts = Counter(r['root_id'] for r in anchors)
    ids = Counter(r['manc_match_id'] for r in anchors)
    for n in nodes:
        key = n['mancBodyid']
        if key is not None:
            if not key.is_integer():
                raise ValueError('not an integer MANC identifier')
            by_id[str(int(key))].append(n)
        if (n['superclass']=='vnc_intrinsic' and n['somaSide']=='L'
                and n['somaNeuromere']=='T1' and n['mancType']):
            male_by_type[n['mancType']].append(n['bodyId'])
    for r in anchors:
        if (r['class'],r['side'],r['soma_division'])!=('IN','L','T1'):
            continue
        root, m, kind = r['root_id'], r['manc_match_id'], r['type']
        if not root.isdecimal() or counts[root]!=1:
            reasons['nonunique_or_missing_root'] += 1
            continue
        fanc_by_type[kind].append(root)
        if not m.isdecimal() or ids[m]!=1:
            reasons['ambiguous_manc_anchor'] += 1
        elif len(by_id[m])!=1:
            reasons['no_prediction' if not by_id[m] else 'multiple_predictions'] += 1
        elif by_id[m][0]['bodyId'] not in male_by_type[kind]:
            reasons['incompatible_type_segment_or_side'] += 1
        else:
            b = by_id[m][0]['bodyId']
            exact[root] = dict(kind=kind,FANC=[root],MaleCNS=[b],manc=m)
            reasons['individual'] += 1
    grouped = {k:dict(kind=k,FANC=sorted(fanc_by_type[k]),MaleCNS=sorted(male_by_type[k]))
               for k in sorted(fanc_by_type.keys() & male_by_type.keys())}
    return dict(individual=exact,grouped=grouped),reasons


def male_links(graph, nodes, partners):
    sensory = {n['bodyId']:n['type'] for n in nodes if n['entryNerve']=='ProLN'
               and n['rootSide']=='L' and n['subclass']=='chordotonal organ'}
    out, back = defaultdict(Counter), defaultdict(Counter)
    for target in partners:
        for src,edge,n in graph.inputs(target):
            if src in sensory:
                out[target][sensory[src]] += n
    for target, kind in sensory.items():
        for src,edge,n in graph.inputs(target):
            if src in partners:
                back[src][kind] += n
    return dict(downstream=out,upstream=back),sensory


def determinant(a,b):
    return a[0]*b[1]-a[1]*b[0]


def decision(a,b):
    if a and b:
        return 'conflict'
    return 'forward' if a else ('swapped' if b else 'unresolved')


def compare(rows):
    complete = {k for k,v in rows.items() if min(v['FANC']+v['MaleCNS'])>0}
    summary = {}
    for mode, pool in [('recorded',sorted(rows)),('all_positive',sorted(complete))]:
        events = []
        for a,b in combinations(pool,2):
            df, dm = (determinant(rows[a][z],rows[b][z]) for z in ('FANC','MaleCNS'))
            events.append((a,b,df,dm))
        def count(omit):
            signs = Counter((int(x*y>0)-int(x*y<0)) for a,b,x,y in events
                            if omit!=a and omit!=b)
            return dict(forward=signs[1],swapped=signs[-1],tie=signs[0],
                        decision=decision(signs[1],signs[-1]))
        summary[mode] = dict(partners=len(pool),**count(None),
                             omit={i:count(i) for i in pool},determinants=events)
    return summary


def analyze(resources, source):
    graph = Anatomy(resources,resources/'status.csv')
    fields = ['bodyId','superclass','subclass','entryNerve','rootSide','type',
              'mancType','mancBodyid','somaNeuromere','somaSide']
    nodes = read_table(resources/'nodes.feather',columns=fields).to_pylist()
    f, classes, anchors, rev = fanc_tables(source)
    maps, counts = correspondence(nodes,anchors)
    partners = {i for mapping in maps.values() for row in mapping.values() for i in row['MaleCNS']}
    m, sensory = male_links(graph,nodes,partners)
    answer = dict(graph=GRAPH_ID,lee=rev,neck_sha256=NECK,FANC_left_T1=classes,
                  left_proln=sorted(sensory.items()),assignment_hypotheses=ORDER,
                  matching_counts=counts,mappings=maps,contrasts={},
                  scope='anatomical ordering under a proposed correspondence only')
    for name, mapping in maps.items():
        for arm in f:
            for pair,(fc,mc) in ORDER.items():
                rows = {}
                coverage = Counter()
                for key, entry in mapping.items():
                    fr = [sum(f[arm][i][t] for i in entry['FANC']) for t in fc]
                    mr = [sum(m[arm][i][t] for i in entry['MaleCNS']) for t in mc]
                    if sum(fr) or sum(mr):
                        rows[key] = dict(type=entry['kind'],FANC=fr,MaleCNS=mr)
                        coverage['both' if sum(fr) and sum(mr) else
                                 ('FANC_only' if sum(fr) else 'MaleCNS_only')] += 1
                joint = {k:v for k,v in rows.items() if sum(v['FANC']) and sum(v['MaleCNS'])}
                answer['contrasts']['/'.join((name,arm,pair))] = dict(
                    rows=rows,coverage=coverage,**compare(joint))
    return answer


if __name__ == '__main__':
    result = analyze(Path(argv[1]),Path(argv[2]))
    Path(argv[3]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['matching_counts'])
    for key,t in result['contrasts'].items():
        print(key,t['coverage'],[(u['forward'],u['swapped'],u['tie'],u['decision'])
                                 for u in (t['recorded'],t['all_positive'])])
        for name,row in t['rows'].items():
            if sum(row['FANC']) and sum(row['MaleCNS']):
                print(name,row['type'],row['FANC'],row['MaleCNS'])
