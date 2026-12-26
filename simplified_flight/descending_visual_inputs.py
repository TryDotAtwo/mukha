"""Targeted census of descending visual inputs in the released MaleCNS graph."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pyarrow.feather as feather

from .flight_vision import BODY_IDS_SHA256
from .premotor_phase_check import VISUAL, BACKGROUND
from .t5_ct1_slice import GRAPH_FILES, GRAPH_ID

RELEASE = 'https://github.com/TryDotAtwo/mukha/releases/download/data-2026-09-27/mukha-data-derived.zip'
OCC = re.compile(r'ocell|^ocg|^ocp|^oc[123]($|[_-])',re.I)
FAMILIES = ('DNp20','DNp22','DNp15')


def load(local):
    inputs = {**GRAPH_FILES,'body_ids.npy':BODY_IDS_SHA256}
    result = {}
    with tempfile.TemporaryFile() as cache:
        if local is None:
            with urlopen(RELEASE,timeout=90) as response:
                for block in iter(lambda:response.read(2**20),b''):
                    cache.write(block)
            cache.seek(0)
        with ZipFile(cache if local is None else local) as bundle:
            for file,digest in inputs.items():
                matches = [p for p in bundle.namelist() if p.split('/')[-2:]==['malecns_v1_candidates',file]]
                if len(matches)!=1:
                    raise ValueError((file,matches,[p for p in bundle.namelist() if p.endswith(file)][:10]))
                data = bundle.read(matches[0])
                if sha256(data).hexdigest()!=digest:
                    raise ValueError('graph dependency differs '+file)
                if file.endswith('.npy'):
                    result[file] = np.load(io.BytesIO(data),allow_pickle=False)
                else:
                    result[file] = feather.read_table(io.BytesIO(data))
    return result


def census(data):
    ids,ptr,col,count = [data[k+'.npy'] for k in ('body_ids','indptr','indices','synapse_counts')]
    table=data['nodes.feather']
    fields=[f for f in ('bodyId','compact_index','type','instance','somaSide','rootSide',
                        'class','superclass','subclass','cellBodyFiber','nerve','inputRois','systematicType')
            if f in table.column_names]
    print('FIELDS',table.column_names,flush=True)
    records=table.select(fields).sort_by('compact_index').to_pylist()
    if not np.array_equal([r['bodyId'] for r in records],ids):
        raise ValueError('body id order')
    kind=[r.get('type') or '?' for r in records]
    labels=('type','instance','class','superclass','subclass','nerve','systematicType')
    possible={i for i,r in enumerate(records) if any(OCC.search(str(r.get(k) or '')) for k in labels)}
    print('LABELS',len(possible),Counter(kind[i] for i in possible).most_common(30))
    def ident(i):
        return {k:records[i].get(k) for k in ('bodyId','type','instance','somaSide','rootSide','class','superclass')}
    def incoming(i):
        z=range(int(ptr[i]),int(ptr[i+1]))
        return [(int(col[e]),int(count[e]),e) for e in z]
    def report(i):
        edges=incoming(i)
        types=Counter()
        for u,n,e in edges:
            types[kind[u]]+=n
        tagged = [dict(**ident(u),contacts=n,edge=e) for u,n,e in edges if u in possible]
        vs = [dict(**ident(u),contacts=n,edge=e) for u,n,e in edges if kind[u]=='VS']
        return dict(**ident(i),all_contacts=sum(types.values()),n_sources=len(edges),
                    oc_candidate_contacts=sum(r['contacts'] for r in tagged),
                    vs_contacts=sum(r['contacts'] for r in vs),candidates=tagged,vs=vs,
                    by_type=dict(types.most_common()))
    d={i:report(i) for i,x in enumerate(kind) if x in FAMILIES}
    cand={int(r['bodyId']) for z in d.values() for r in z['candidates']}
    upstream={int(ids[i]):report(i) for i in possible if int(ids[i]) in cand}
    for item in d.values():
        print('CELL',json.dumps({k:v for k,v in item.items() if k not in ('candidates','vs','by_type')}),
              'top',list(item['by_type'].items())[:10],
              'tagged',sorted({(str(u['type']),u['bodyId'],u['contacts']) for u in item['candidates']})[:22],flush=True)
    for i,z in list(upstream.items())[:20]:
        print('PRE',i,z['type'],z['instance'],list(z['by_type'].items())[:7])
    for src,dst,n,e in (VISUAL,*BACKGROUND):
        if int(ids[col[e]])!=src or int(ids[np.searchsorted(ptr,e,side='right')-1])!=dst or int(count[e])!=n:
            raise ValueError(f'edge {e} mismatch')
    print('PAIRS',VISUAL,BACKGROUND)
    return dict(graph=GRAPH_ID,fields=fields,source=RELEASE,targets=list(d.values()),upstream=upstream,
                scope='Included incoming pairs across the whole CNS. Lexical annotation matches are candidates. No physiological weights are inferred.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--zip',type=Path)
    args=parser.parse_args()
    Path('descending-inputs.json').write_text(json.dumps(census(load(args.zip)),indent=2,allow_nan=False)+'\n')
