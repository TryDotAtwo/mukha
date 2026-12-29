"""Which signed arrivals prevent a first spike on the observed schedules?"""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from pyarrow.feather import read_table

from .thermal_escape_replay import A, B, C, REST, DELAY, THRESHOLD, GRAPH

PARENT = ('https://github.com/TryDotAtwo/mukha/releases/download/pitch-crossed-20261229/pitch-crossed.zip',
          'f4f3ce61e071455efa1be578791cc34487cea4bdc3b102df8a3b7d1654577f90')


def checked(url, digest):
    with urlopen(url, timeout=120) as f:
        data = f.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError('input changed')
    return BytesIO(data)


def currents(n, arrivals, sources, labels, spec):
    """Every source has its own column. Stop before any motor reset."""
    charge = np.zeros((n, len(sources)))
    transmitter = []
    for k, (x, edge, m, w, count, cell_type) in enumerate(sources):
        label = labels[x]
        transmitter.append(label)
        if spec['shared_assumptions'][label] * spec['weight_mv_per_contact'] * m != w:
            raise ValueError(('different sign or unit', x, edge))
        for t in arrivals[x]:
            if t < n:
                charge[t, k] += w
    dv = np.zeros_like(charge)
    g = np.zeros(len(sources))
    for t in range(n-1):
        g = B*g + charge[t]
        dv[t+1] = A*dv[t] + C*g
    return np.asarray(transmitter), dv


def summary(dv, labels, sources):
    positive = np.maximum(dv, 0).sum(1)
    negative = np.minimum(dv, 0).sum(1)
    glut = dv[:, labels == 'glutamate'].sum(1)
    agg = np.zeros(len(dv))
    kinds = {}
    for label in sorted(set(labels)):
        comp = dv[:, labels == label].sum(1)
        agg += comp
        kinds[str(label)] = dict(min_mv=float(comp.min()), max_mv=float(comp.max()))
    # Integrated contributions avoid choosing an advantageous latency.
    ordered = sorted(((float(dv[:,i].sum()),int(row[0]),str(labels[i]),row[-1] or '?')
                      for i,row in enumerate(sources)))
    largest = min(ordered, default=None)
    peak = int(positive.argmax())
    def best(delta):
        return float(REST + delta.max())
    return dict(no_negative_peak_mv=best(positive),
                doubled_positive_alone_peak_mv=best(2*positive),
                same_glutamate_magnitude_opposite_sign_peak_mv=best(positive + negative - 2*glut),
                no_glutamate_peak_mv=best(positive + negative - glut),
                positive_peak_tick=peak, negative_mv_at_positive_peak=float(negative[peak]),
                strongest_inhibitor=largest if largest and largest[0]<0 else None,
                contributions_mv_tick=ordered, by_transmitter=kinds)


def main():
    with ZipFile(checked(*PARENT)) as z:
        d = json.loads(z.read('crossed/crossed.json'))
    if d['graph'] != GRAPH or d['threshold_mv'] != THRESHOLD:
        raise ValueError('different graph or threshold')
    files = json.loads(Path('reports/malecns_source_lock.json').read_text())['files']
    ref, = [r for r in files if r['name'].startswith('body-neurotransmitters-')]
    nt = read_table(checked(ref['pinned_url'],ref['sha256']),columns=['body','consensus_nt'])
    labels = dict(zip(nt['body'].to_pylist(), nt['consensus_nt'].to_pylist(), strict=True))
    spec = json.loads(Path('reports/malecns_sign_diagnostic.json').read_text())['spec']
    result = dict(parent=PARENT, annotation_sha=ref['sha256'], units='mV, ticks of 0.1 ms', arms={})
    with ZipFile(checked(*d['source'])) as records:
        for arm, cells in d['terminals'].items():
            arrivals = defaultdict(list)
            with np.load(BytesIO(records.read('ambient-live-'+arm+'/live.npz')),allow_pickle=False) as z:
                for t,x in z['events']:
                    arrivals[int(x)].append(int(t)+DELAY)
            rows = result['arms'][arm] = {}
            for y, row in cells.items():
                if row['spikes']:
                    continue
                n = row['voltage_samples_matched']
                src = row['arriving_sources']
                if any(sum(t<n for t in arrivals[x]) != count for x,_,_,_,count,_ in src):
                    raise ValueError('arrival count')
                types, dv = currents(n, arrivals, src, labels, spec)
                rows[y] = item = summary(dv, types, src)
                brief = {k:v for k,v in item.items() if k!='contributions_mv_tick'}
                print('BRAKE', arm, y, json.dumps(brief, allow_nan=False), flush=True)
    out = Path('vertical')
    out.mkdir(exist_ok=True)
    (out/'motor-inputs.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
