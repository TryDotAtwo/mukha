"""Compare geometric and SWC path distances at selected CT1 contact sites."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


SWC_SHA = 'e12a20cb8aee8ae9c3d3232bd84a09742826ac81d61898e4e27e37c4ea5edf2b'
CONTACT_SHA = '7855def2500f70bb13c59ff04bdb8696e13aad0a1359dec5c98f83749954ed30'
UM_PER_VOXEL = .008


def run(swc_path, contact_path):
    raw, contacts = swc_path.read_bytes(), contact_path.read_bytes()
    if sha256(raw).hexdigest() != SWC_SHA or sha256(contacts).hexdigest() != CONTACT_SHA:
        raise ValueError('expected the pinned CT1 SWC and reconciled contact dataset')
    swc = np.loadtxt(BytesIO(raw), usecols=(0, 2, 3, 4, 6))
    ids, xyz, parent_id = swc[:, 0].astype(np.int64), swc[:, 1:4], swc[:, -1].astype(np.int64)
    child = np.flatnonzero(parent_id >= 0)
    parent = np.searchsorted(ids, parent_id[child])
    if (not np.isfinite(swc).all() or np.any(np.diff(ids) <= 0) or np.any(parent >= len(ids)) or
            np.any(ids[parent] != parent_id[child]) or np.any(parent >= child)):
        raise ValueError('CT1 skeleton is not a finite parent-before-child SWC forest')
    start, vectors = xyz[parent], xyz[child] - xyz[parent]
    lengths_sq = np.einsum('ij,ij->i', vectors, vectors)
    lengths = np.sqrt(lengths_sq)
    graph = csr_matrix((lengths, (parent, child)), shape=(len(ids), len(ids)))

    def project(point):
        delta = np.asarray(point) - start
        numerator = np.einsum('ij,ij->i', delta, vectors)
        fraction = np.divide(numerator, lengths_sq, out=np.zeros_like(numerator), where=lengths_sq > 0)
        np.clip(fraction, 0., 1., out=fraction)
        residual = delta - vectors * fraction[:, None]
        distances_sq = np.einsum('ij,ij->i', residual, residual)
        index = int(np.argmin(distances_sq))
        return index, fraction[index], np.sqrt(distances_sq[index])

    def endpoints(edge, fraction):
        return ((int(parent[edge]), lengths[edge] * fraction),
                (int(child[edge]), lengths[edge] * (1. - fraction)))

    derived = []
    for target in json.loads(contacts)['outputs_reconciled_by_pair']:
        for synapse in target['locations']:
            a, u, r = project(synapse['pre_xyz'])
            ends_a = endpoints(a, u)
            distance = dijkstra(graph, directed=False, indices=[i for i, _ in ends_a])
            for family, links in synapse['nearby_inputs'].items():
                for rank, peer in enumerate(links['nearest_distinct_bodies'], start=1):
                    b, v, s = project(peer['post_xyz'])
                    ends_b = endpoints(b, v)
                    if a == b:
                        cable = lengths[a] * abs(u-v)
                    else:
                        cable = min(da + distance[k, j] + db for k, (_, da) in enumerate(ends_a)
                                    for j, db in ends_b)
                    derived.append({'t5': target['post_body'], 'ct1_output': synapse['annotation_id'],
                                    'input_family': family, 'input_body': peer['pre_body'],
                                    'ct1_input': peer['annotation_id'], 'geometric_rank': rank,
                                    'geometry_um': peer['distance_um'],
                                    'projection_error_um': [r * UM_PER_VOXEL, s * UM_PER_VOXEL],
                                    'swc_segment_children': [int(ids[child[a]]), int(ids[child[b]])],
                                    'swc_path_um': float(cable * UM_PER_VOXEL) if np.isfinite(cable) else None})
    return {'scope': 'swc_path_between_reconciled_ct1_contacts',
            'swc_sha256': SWC_SHA, 'contact_sha256': CONTACT_SHA, 'coordinate_unit_nm': 8,
            'swc_nodes': len(ids), 'swc_roots': int(np.count_nonzero(parent_id < 0)), 'pairs': derived}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--swc', type=Path, required=True)
    parser.add_argument('--contacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = run(args.swc, args.contacts)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
