"""Bound the isolated VP2 input to the four named PPL101 relays."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

from .flight_reinforcement import VP2
from .flight_vision import BODY_IDS_SHA256
from .t5_ct1_slice import GRAPH_FILES
from .t5_path_anatomy import GRAPH_ID


TARGETS = (10175, 11921, 519866, 68086)
DT_MS, TAU_M_MS, TAU_S_MS = .1, 20., 5.
REFRACTORY_TICKS, NONREFRACTORY_ROW = 22, 2403
WEIGHT_PER_CONTACT, THRESHOLD_GAP_MV = .02, 7.


def run(root):
    arrays = {}
    for name in ('body_ids.npy', 'indptr.npy', 'indices.npy', 'synapse_counts.npy'):
        path = root / name
        with path.open('rb') as stream:
            expected = BODY_IDS_SHA256 if name == 'body_ids.npy' else GRAPH_FILES[name]
            if file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'wrong input {name}')
        arrays[name] = np.load(path, mmap_mode='r', allow_pickle=False)
    ids, ptr, src, counts = arrays.values()
    wanted = {body for _, body, _ in VP2} | set(TARGETS)
    rows = {int(ids[i]): int(i) for i in np.flatnonzero(np.isin(ids, list(wanted)))}
    source_bodies = {body for _, body, _ in VP2}
    if set(rows) != wanted or NONREFRACTORY_ROW in (rows[body] for body in source_bodies):
        raise ValueError('wrong body identities or VP2 refractory profile')
    a, b = math.exp(-DT_MS / TAU_M_MS), math.exp(-DT_MS / TAU_S_MS)
    c = (a - b) * TAU_S_MS / (TAU_M_MS - TAU_S_MS)
    result = {}
    for target in TARGETS:
        row = rows[target]
        paths = []
        for edge in range(ptr[row], ptr[row + 1]):
            pre = int(ids[src[edge]])
            if pre in source_bodies:
                paths.append({'pre': pre, 'edge': edge, 'contacts': int(counts[edge])})
        total = sum(p['contacts'] for p in paths)
        synapse = total * WEIGHT_PER_CONTACT / -math.expm1(-REFRACTORY_TICKS * DT_MS / TAU_S_MS)
        dv = c * synapse / -math.expm1(-DT_MS / TAU_M_MS)
        result[str(target)] = {'paths': paths, 'sum_contacts': total,
                               'synaptic_trace_upper': synapse, 'voltage_upper_mV_above_rest': dv,
                               'below_spike_threshold': dv < THRESHOLD_GAP_MV}
    return {'scope': 'isolate the direct VP2 input with named relays initially at rest',
            'graph_sha256': GRAPH_ID, 'threshold_gap_mV': THRESHOLD_GAP_MV,
            'minimum_source_isi_ticks': REFRACTORY_TICKS, 'results': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
