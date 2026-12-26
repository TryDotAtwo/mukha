"""Which sensory inputs and which VS contacts reach annotated OCG cells?"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from .descending_visual_inputs import GRAPH_ID, RELEASE, load
from .dnovs2_phase_replay import VS
from .premotor_phase_check import VISUAL


def inspect(data):
    ids,ptr,col,count = [data[k+'.npy'] for k in ('body_ids','indptr','indices','synapse_counts')]
    table=data['nodes.feather']
    fields=['bodyId','compact_index','type','instance','receptorType','entryNerve','superclass',
            'class','subclass','supertype','synonyms','flywireType','matchingNotes','group','rootSide']
    records=table.select(fields).sort_by('compact_index').to_pylist()
    if not np.array_equal([r['bodyId'] for r in records],ids):
        raise ValueError('body order mismatch')
    kind=[str(r['type'] or '?') for r in records]
    idx={r['bodyId']:i for i,r in enumerate(records)}
    targets={i for i,x in enumerate(kind) if x.startswith('OCG')}
    dn=idx[VISUAL[0]]
    vs=idx[VS]
    if not targets or kind[dn]!='DNp22' or kind[vs]!='VS':
        raise ValueError('target identities differ')
    # Query annotation fields, including receptor and nerve. No name
    # match alone establishes a peripheral receptor identity.
    hint=re.compile(r'ocell|retinul|(?<![a-z0-9])(?:rh2|OPR|OCN|OCP|OC[123])(?![a-z0-9])',re.I)
    photoreceptor=re.compile(r'photorecept|retinul|(?:^|\W)R[1-8](?![0-9])',re.I)
    def desc(i):
        return ' '.join(str(v) for v in records[i].values() if v is not None)
    def row(i):
        return {k:v for k,v in records[i].items() if v is not None and k!='compact_index'}
    def edges(i):
        return [(int(col[e]),int(count[e]),e) for e in range(int(ptr[i]),int(ptr[i+1]))]
    incoming={i:edges(i) for i in targets|{dn}}
    direct={s for i in targets for s,n,e in incoming[i]}
    matches={i for i in range(len(ids)) if hint.search(desc(i))}
    photo={i for i in direct if photoreceptor.search(desc(i))}
    modality=Counter()
    types=Counter()
    for i in direct:
        r=records[i]
        types[kind[i]]+=1
        modality[str((r['superclass'],r['receptorType'],r['entryNerve']))]+=1
    def summary(i):
        return dict(body=int(ids[i]),kind=kind[i],inputs=len(incoming[i]),
                    total_contacts=sum(n for s,n,e in incoming[i]),
                    photo_hint=sum(n for s,n,e in incoming[i] if s in photo),
                    eye_hint=sum(n for s,n,e in incoming[i] if s in matches),
                    vs_contacts=sum(n for s,n,e in incoming[i] if s==vs),
                    to_dn=sum(n for s,n,e in incoming[dn] if s==i))
    pathways=[summary(i) for i in sorted(targets)]
    compact=dict(graph=GRAPH_ID,ocg_cells=len(targets),sources=len(direct),
                 untyped_sources=types['?'],eye_hint_global=len(matches),
                 eye_hint_direct=len(matches&direct),receptor_label_direct=len(photo),
                 vs_body=VS,dn_body=VISUAL[0],vs_direct_contacts=summary(dn)['vs_contacts'],
                 via_ocg=[p for p in pathways if p['vs_contacts'] and p['to_dn']])
    print('BOUNDARY',json.dumps(compact),flush=True)
    print('MATCHES',Counter(kind[i] for i in matches).most_common(16),flush=True)
    print('MODALITY',modality.most_common(24),flush=True)
    print('PHOTO',Counter(kind[i] for i in photo).most_common(24),flush=True)
    print('DIRECT',Counter(kind[i] for i in matches&direct).most_common(24),flush=True)
    return dict(summary=compact,source=RELEASE,modalities=modality,source_types=types,
                global_hits=[row(i) for i in sorted(matches)],pathways=pathways,
                all_inputs={str(ids[i]):[dict(body=int(ids[s]),edge=e,n=n) for s,n,e in incoming[i]]
                            for i in sorted(incoming)},
                cells={str(ids[i]):row(i) for i in sorted(targets|direct|{vs,dn})})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--zip',type=Path)
    a=parser.parse_args()
    result=inspect(load(a.zip))
    Path('eye-boundary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
