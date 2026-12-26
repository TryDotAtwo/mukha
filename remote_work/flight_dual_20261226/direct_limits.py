"""Upper bounds on direct point transmission, with the mounted CSR only.
Uses the same packed train maximum as descending_point_closure.envelope.
"""
from decimal import Decimal, localcontext
import json
from pathlib import Path
import numpy as np

base = Path('inputs/graph')
ids, row, col, count = (np.load(base/(k+'.npy'), mmap_mode='r', allow_pickle=False)
                        for k in ('body_ids','indptr','indices','synapse_counts'))
assert (len(ids),len(col)) == (167216,25587572)
with localcontext() as ctx:
    ctx.prec = 70
    a,b = Decimal('-.005').exp(),Decimal('-.02').exp()
    k = max(Decimal('.02')/3*(a**j/(1-a**22)-b**j/(1-b**22)) for j in range(1,23))
    assert 153*k < 7 < 154*k
sets = {'VS':[10112], 'DNp15':[11215,12069]}
targets = {'VS':[10059,11872], 'DNp15':[903152,804343,801678,813696]}
result = dict(peak_mv_per_contact=float(k),minimum_spacing_ticks=22,threshold_gap_mv=7,
              direct={},scope='Only the specified sources, point profile, no other input, empty initial queues.')
for key,src in sets.items():
    idx = np.searchsorted(ids,src)
    assert list(ids[idx])==src and 12569 not in src
    edges = np.flatnonzero(np.isin(col,idx))
    post = np.searchsorted(row,edges,side='right')-1
    units = np.bincount(post,weights=count[edges],minlength=len(ids)).astype(int)
    units[idx]=0
    order = int(units.argmax())
    entries = {}
    for t in targets[key]:
        z = int(np.searchsorted(ids,t))
        assert ids[z]==t
        hits = edges[post==z]
        n = int(units[z])
        entries[t] = dict(direct_contacts=n,from_bodies=[int(x) for x in ids[col[hits]]],
                         max_mv=float(n*k),missing_contacts=max(0,154-n),
                         total_anatomical_contacts=int(count[row[z]:row[z+1]].sum()))
    result['direct'][key]=dict(sources=src,targets=entries,outgoing_pairs=len(edges),
            outgoing_contacts=int(count[edges].sum()),strongest_other=int(ids[order]),
            max_contacts=int(units[order]),max_direct_mv=float(int(units[order])*k))
print(json.dumps(result,indent=2))
