"""Read observed serotonin-receptor counts in the annotated clock clusters.

Only a small aggregate is written. Sources belong to Ma et al., eLife 2021.
"""
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import tarfile


GEO='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157504/suppl/GSE157504_RAW.tar'
LABELS=('https://raw.githubusercontent.com/rosbashlab/scRNA_seq_clock_neurons/'
        'c8641b1354bd8c663c085cf05406050d6a6c2115/clock_neurons_annotation.csv')
INPUTS={GEO:'ad4e99a063214780d61346b54e79fdb751e1a9c64efbcb0705fd04d42594c2bf',
        LABELS:'acf34eb2c550febc40b1eb228fcd87ce59b9ecdb7f5cec8b5ebf3c29bdb2debe'}
GENES=('5-HT1A','5-HT1B','5-HT2A','5-HT2B','5-HT7')


def key(cell):
    # The GEO header has R's X prefix. The supplied DD identities use zt
    # for the phase token called CT in GEO. Keep DD/LD, phase number,
    # collection, plate and barcode, so this cannot merge DD and LD.
    return re.sub(r'^X(?=\d)','',cell).replace('_ZT','_zt').replace('_CT','_zt')


def count(archive,labels):
    for source,path in zip((GEO,LABELS),(archive,labels),strict=True):
        with path.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=INPUTS[source]:
                raise ValueError('different clock source '+source)
    annotation={}
    with labels.open(newline='') as f:
        rows=csv.DictReader(f)
        for row in rows:
            ident=key(row[''])
            if ident in annotation or row['experiment'] not in ident or row['time'] not in ident:
                raise ValueError('ambiguous annotation '+ident)
            annotation[ident]=(row['Idents'],row['Repeats'])
    if not any(k=='29:LPN' for k,r in annotation.values()):
        raise ValueError('no LPN')
    obs={}
    identifiers=set()
    with tarfile.open(archive,'r:') as bundle:
        for member in bundle:
            with gzip.GzipFile(fileobj=bundle.extractfile(member)) as f:
                names=[key(x) for x in next(csv.reader([f.readline().decode()]))[1:]]
                if len(set(names))!=len(names) or identifiers.intersection(names):
                    raise ValueError('nonunique clock markers')
                identifiers.update(names)
                hits={i:x for i,x in enumerate(names) if x in annotation}
                data={}
                for raw in f:
                    if not raw.startswith(b'"5-HT'):
                        continue
                    name,*values=next(csv.reader([raw.decode()]))
                    if name not in GENES or name in data or len(values)!=len(names):
                        raise ValueError(('unexpected receptor row',member.name,name))
                    data[name]=[int(v) for v in values]
                    if min(data[name])<0:
                        raise ValueError('negative UMI')
                if set(data)!=set(GENES):
                    raise ValueError(('missing receptor',member.name,set(GENES)-data.keys()))
                for i,cell in hits.items():
                    obs[cell]=tuple(data[g][i] for g in GENES)
    if obs.keys()!=annotation.keys():
        raise ValueError('incomplete join')
    def summary(names):
        return dict(cells=len(names),detected={g:sum(obs[x][i]>0 for x in names)
                                            for i,g in enumerate(GENES)},
                    umi={g:sum(obs[x][i] for x in names) for i,g in enumerate(GENES)})
    groups={}
    for k,yes in [('LPN',True),('other_retained_clock',False)]:
        cells=[x for x,(label,r) in annotation.items() if (label=='29:LPN')==yes]
        groups[k]=dict(pooled=summary(cells),by_repeat={
            r:summary([x for x in cells if annotation[x][1]==r])
            for r in sorted({r for _,r in annotation.values()})})
    return dict(sources=INPUTS,cluster='29:LPN',barcodes=len(identifiers),
                retained=len(annotation),groups=groups,receptor_function_identified=False,
                counts_are_independent_animals=False)


if __name__=='__main__':
    counts,cells,out=map(Path,sys.argv[1:])
    result=count(counts,cells)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['groups']['LPN'])
    print(result['groups']['other_retained_clock']['pooled'])
