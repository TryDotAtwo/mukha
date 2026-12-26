"""Compare the pre-existing MaleCNS consensus with FlyWire 783 by annotated type.

No sign selection from output spikes. Restrict transfers to unanimous chemical
identities. Count contradictory and missing calls as uncertainty.
"""
from collections import Counter,defaultdict
from hashlib import sha1
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from pyarrow.feather import read_table

from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry
from .first_chemistry_event import observed

REPO='flyconnectome/flywire_annotations'
REV='a83b2776d60d5764cef36b927f5f9679c16c47a2'
TABLE='supplemental_files/Supplemental_file1_neuron_annotations.tsv'
BLOB='02e72f6c8161d3465f77fec0edf96c5d98027a9e'
CHEMICALS={'acetylcholine','glutamate','gaba','histamine','dopamine','serotonin','octopamine'}
ALIASES=dict(ach='acetylcholine',glut='glutamate',glu='glutamate',gaba='gaba',his='histamine',
             hist='histamine',da='dopamine',dop='dopamine',ser='serotonin',oct='octopamine',oa='octopamine',
             **{'5ht':'serotonin','5-ht':'serotonin'})


def transmitter(v):
    word=(v or '').strip().lower()
    return ALIASES.get(word,word) if word else 'missing'


def external():
    with urlopen(f'https://raw.githubusercontent.com/{REPO}/{REV}/{TABLE}',timeout=120) as f:
        data=f.read()
    if sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=BLOB:
        raise ValueError('FlyWire release identity')
    reader=csv.DictReader(StringIO(data.decode('utf-8-sig')),delimiter='\t')
    required={'root_id','cell_type','top_nt','top_nt_conf'}
    if not required<=set(reader.fieldnames):
        raise ValueError(reader.fieldnames)
    rows=defaultdict(list)
    seen=set()
    for line in reader:
        identity=line['root_id']
        if not identity or identity in seen:
            raise ValueError('duplicate or missing FlyWire root')
        seen.add(identity)
        kind=(line['cell_type'] or '').strip()
        if kind:
            rows[kind].append((transmitter(line['top_nt']),line['top_nt_conf']))
    print('FAFB',REV,len(seen),len(rows),dict(Counter(k for group in rows.values() for k,q in group)),flush=True)
    return rows


def shared(group):
    nt={v for v,x in group}
    return next(iter(nt)) if len(nt)==1 and nt<=CHEMICALS else None


def resolve(a,root,labels,description,lookup):
    tab=read_table(root/'nodes.feather',columns=['bodyId','flywireType'])
    kinds={b:(k or '').strip() for b,k in zip(tab['bodyId'].to_pylist(),tab['flywireType'].to_pylist(),strict=True)}
    agreement=defaultdict(Counter)
    support=Counter()
    unresolved=Counter()
    candidates={}
    groups=defaultdict(list)
    for b in a.lookup:
        i=a.lookup[b]
        k=kinds[b]
        group=lookup.get(k,())
        ext=shared(group)
        label=labels[i]
        if label not in ('unclear','missing_annotation'):
            if ext:
                agreement[k]['same' if label==ext else 'conflict']+=1
                support[label,ext]+=1
            continue
        if label!='unclear':
            continue
        own=description(b)
        local=transmitter(own['individual'])
        known=transmitter(own['ground_truth'])
        if not k:
            reason='no crosswalk'
        elif not group:
            reason='not exact'
        elif not ext:
            reason='mixed or unknown'
        elif known not in ('unclear','missing',ext):
            reason='marker disagreement or noncanonical marker'
        elif local not in ('unclear','missing',ext):
            reason='individual disagreement'
        else:
            candidates[b]=ext
            reason='conditional'
        unresolved[reason]+=1
        groups[k].append(dict(body=b,kind=a.kind[b],local=local,marker=known,
                              confidence=own['confidence'],status=reason))
    matrix=[dict(male=m,external=e,n=v) for (m,e),v in sorted(support.items())]
    compared=sum(support.values())
    matched=sum(v for (m,e),v in support.items() if m==e)
    score=dict(cells=compared,same=matched,types=len(agreement),
               all_same_types=sum(x['conflict']==0 for x in agreement.values()),
               matrix=matrix)
    print('TYPE_SUPPORT',compared,matched,len(agreement),score['all_same_types'],dict(unresolved),flush=True)
    return candidates,kinds,groups,score,dict(unresolved)


def run(root,folder,out):
    first=json.loads((folder/'first.json').read_text())
    a,_,_,_=published(root)
    if first['graph']!=GRAPH_ID:
        raise ValueError('different initial graph')
    spec,labels,lock=chemistry(a,root)
    desc=observed(a,root,lock)
    external_types=external()
    candidates,kinds,groups,score,reasons=resolve(a,root,labels,desc,external_types)
    causes={s['body'] for arm in first['conditions'].values() for p in arm.get('causes',[]) for s in p['sources']}
    active={u['body'] for arm in first['conditions'].values() for u in arm.get('ambiguous_firings',[])}
    detailed={}
    for t in sorted({kinds[b] for b in causes}):
        group=external_types.get(t,())
        detail=dict(external=list(group),unclear_male=groups[t],call=shared(group))
        detailed[t]=detail
        print('TYPE_CAUSE',repr(t),list(group),detail['call'],
              [(r['body'],r['local'],r['confidence'],r['status']) for r in groups[t] if r['body'] in causes],flush=True)
    events={}
    for b in sorted(active):
        t=kinds[b]
        events[b]=dict(kind=a.kind[b],flywire=t,
                external=dict(Counter(k for k,q in external_types.get(t,()))),
                proposal=candidates.get(b))
    resolved=set(candidates)
    print('TYPE_ACTIVITY',len(active),len(active&resolved),len(causes),len(causes&resolved),
          dict(Counter(candidates[b] for b in active&resolved)),flush=True)
    data=dict(graph=GRAPH_ID,external_version=REV,external_table=TABLE,known_comparison=score,
              unclear=reasons,cause_types=detailed,active_unclear=events,
              hypotheses=candidates,source_chemistry=lock,
              scope='cross-specimen classifier concordance and conditional transfer only')
    out.mkdir(exist_ok=True)
    (out/'homologs.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
