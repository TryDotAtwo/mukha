"""Compare prefix spike counts with the five-second Huang baseline observable."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import sys
from urllib.request import urlopen

from openpyxl import load_workbook

from .thermal_escape_replay import GRAPH


FILES = {
    'PPL101': (15, 'Panel f', 'PPL1-γ1pedc', 'fa8c8df029712d970a6e39d2e017207fbe424eb2da84bb04cc69b54a52c3f256'),
    'MBON11': (16, 'Panel g', 'MBON-γ1pedc', '1b3f7992d73c0819b835d44a97cf5ea7b9675e9809c136e8b6a0b32175cc1214'),
}
DURATION_S = 5  # Extended Data Figures 5f and 6g


def describe(xs):
    return dict(mean=statistics.mean(xs), min=min(xs),max=max(xs),
                sem=statistics.stdev(xs)/math.sqrt(len(xs)))


def reference(directory=None):
    result = {}
    for role,(num,sheet,cell,digest) in FILES.items():
        name = f'41586_2024_7819_MOESM{num}_ESM.xlsx'
        url = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC11525173.1/'+name
        if directory:
            data = (Path(directory)/name).read_bytes()
        else:
            with urlopen(url) as stream:
                data = stream.read()
        if sha256(data).hexdigest()!=digest:
            raise ValueError('changed spike-rate workbook')
        book = load_workbook(BytesIO(data), read_only=True, data_only=True)
        rows = list(book[sheet].values)
        book.close()
        cols = [i for i,name in enumerate(rows[2]) if name=='Pre']
        if (cell not in rows[0][0] or [rows[1][i] for i in cols] !=
               ['Before CS+ odor delivery','Before CS– odor delivery']):
            raise ValueError('unrecognized pretraining layout')
        first = rows[3:next(i for i,r in enumerate(rows) if r[0]=='AVG')]
        if [r[0] for r in first] != [f'Fly#-{i+1}' for i in range(12)]:
            raise ValueError('expected one pretraining pair for each of 12 flies')
        pair = [[r[i] for i in cols] for r in first]
        if any(type(x) not in (float,int) or not 0<=x<math.inf for r in pair for x in r):
            raise ValueError('incomplete baseline')
        a,b = zip(*pair)
        result[role] = dict(url=url,sha256=digest,sheet=sheet,n=len(pair),
            before_plus_Hz=describe(a),before_minus_Hz=describe(b),
            within_fly_mean_Hz=describe([statistics.mean(x) for x in pair]),
            largest_count_equivalent=DURATION_S*max(*a,*b))
    return result


def compare(count,reference):
    return dict(spikes=count, five_s_minimum_mean_Hz=count/DURATION_S,
                already_exceeds_empirical_max=count>reference['largest_count_equivalent'])


def previous(source,ref):
    h=json.loads(Path(source).read_text())
    if h['graph']!=GRAPH:
        raise ValueError('unexpected parent')
    r={}
    for name,row in h['histories'].items():
        summary={}
        for target in row['targets']:
            if target['kind']!='MBON11':
                raise ValueError('unexpected readout')
            summary[str(target['target'])]=compare(len(target['static_spikes']),ref['MBON11'])
            for teacher,observed in target['teachers'].items():
                summary[teacher]=compare(observed['count'],ref['PPL101'])
        r[name]=dict(ticks=row['ticks'],duration_ms=row['ticks']*h['dt_ms'],cells=summary)
    return dict(source=h['run'],observations=r)


if __name__=='__main__':
    ref=reference(*sys.argv[1:])
    print(json.dumps(dict(duration_s=DURATION_S,reference=ref,
               ambient=previous('reports/gamma1_expression.json',ref),
               matched_preparation=False),indent=2,allow_nan=False))
