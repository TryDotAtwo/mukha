"""Extract the fixed anatomical slice and right-eye rays for the CT1 experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .flight_vision import _angles_deg, _receptors
from .t5_path_anatomy import GRAPH_ID, T5_BODIES, T5_TYPED_CONTACT_TOTALS


CABLE_SHA = '915c4f74a16574591b62d8d6e31c25af9ba2011fd56c1ab82b83ebf2acf85561'
GRAPH_FILES = {
    'nodes.feather': '48c7e4acadf9619d83f08b31bb2062b7a9f0a5fa86429ff968aea066ced57f3f',
    'indices.npy': 'd24a26b19f088719ade13220f4b6d5d269633a49f20456c2a4a37942d0a72e0b',
    'indptr.npy': 'e8a40f6043b5fac9d7dc8f9746c2b770672eca3f3bea37b4d8a33935752820fe',
    'synapse_counts.npy': '578f95e75aa4c86600429a05a59d43d9fa9ece67b592f97c938e1d8523f46ba1',
}
FAMILIES = ('Tm2', 'Tm9', 'Tm1', 'Tm4')
FOCAL_LAMINA = ((46996, 32458), (90733, 71978), (52310, 27227), (96215, 64990))


def extract(graph, receptor_table, cable):
    from pyarrow.feather import read_table

    for name, expected in GRAPH_FILES.items():
        with (graph / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'wrong graph input {name}')
    raw = cable.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CABLE_SHA:
        raise ValueError('wrong CT1 cable map')

    receptors = _receptors(receptor_table, graph / 'body_ids.npy')
    right = [(i, body, (h1, h2)) for i, body, side, h1, h2 in receptors if side == 'R']
    angles = _angles_deg(np.asarray([h for _, _, h in right]), -1.)
    rays = {h: list(v) for (_, _, h), v in zip(right, angles)}
    r_by_index = {i: h for i, _, h in right}
    columns = ['bodyId', 'compact_index', 'type', 'instance', 'assignedOlHex1', 'assignedOlHex2']
    nodes = read_table(graph / 'nodes.feather', columns=columns).to_pydict()
    idx = {int(b): int(i) for b, i in zip(nodes['bodyId'], nodes['compact_index'])}
    ids = np.load(graph / 'body_ids.npy', mmap_mode='r')
    ptr, src, counts = (np.load(graph / name, mmap_mode='r') for name in
                        ('indptr.npy', 'indices.npy', 'synapse_counts.npy'))
    if not np.array_equal(ids[nodes['compact_index']], nodes['bodyId']):
        raise ValueError('annotation and CSR disagree on body order')
    nodes_row = {int(i): j for j, i in enumerate(nodes['compact_index'])}

    def row(body):
        i = idx[body]
        return range(int(ptr[i]), int(ptr[i + 1]))

    def identity(body):
        j = nodes_row[idx[body]]
        x, y = (nodes[k][j] for k in ('assignedOlHex1', 'assignedOlHex2'))
        h = (int(x), int(y)) if x is not None and y is not None else None
        return nodes['type'][j], nodes['instance'][j], h

    direct = {}
    for post in T5_BODIES:
        direct[post] = [{'body': int(ids[src[e]]), 'edge': e, 'contacts': int(counts[e])}
                        for e in row(post) if identity(int(ids[src[e]]))[0] in FAMILIES]
        sums = tuple(sum(v['contacts'] for v in direct[post] if identity(v['body'])[0] == f)
                     for f in FAMILIES)
        if sums != T5_TYPED_CONTACT_TOTALS[post][:4]:
            raise ValueError(f'unexpected Tm totals for {post}: {sums}')

    sites = {}
    for pair in json.loads(raw)['pairs']:
        t5, output = pair['t5'], pair['ct1_output']
        sites.setdefault(t5, {}).setdefault(output, []).append({
            'body': pair['input_body'], 'family': pair['input_family'],
            'length_um': pair['swc_path_um'], 'euclidean_um': pair['geometry_um'],
            'geometric_rank': pair['geometric_rank'],
        })
    for post in T5_BODIES:
        if len(sites[post]) != 22 or any(len(v) != 6 for v in sites[post].values()):
            raise ValueError(f'wrong reconciled CT1 output site count for {post}')
    bodies = {p['body'] for points in sites.values() for ps in points.values() for p in ps}
    bodies.update(p['body'] for pairs in direct.values() for p in pairs)
    sources = {}
    for body in sorted(bodies):
        family, instance, h = identity(body)
        sources[body] = {'family': family, 'instance': instance, 'hex': h, 'ray_deg': rays.get(h)}

    focal = []
    for tm, lamina in FOCAL_LAMINA:
        ray = sources[tm]['hex']
        edges = [e for e in row(tm) if ids[src[e]] == lamina]
        retinal = [{'body': int(ids[src[e]]), 'edge': e, 'contacts': int(counts[e])}
                   for e in row(lamina) if r_by_index.get(int(src[e])) == ray]
        if len(edges) != 1 or sources[tm]['ray_deg'] is None:
            raise ValueError(f'focal lamina route or ray missing for {tm}')
        focal.append({'tm': tm, 'lamina': lamina, 'tm_edge': edges[0],
                      'tm_contacts': int(counts[edges[0]]), 'same_ray_r16_edges': retinal})
    return {'schema': 'mukha.t5-local-ct1-slice.v1', 'graph_sha256': GRAPH_ID,
            'verified_graph_inputs': GRAPH_FILES, 'cable_sha256': CABLE_SHA, 'ct1_body': 10009,
            'sources': sources, 'direct': direct, 'sites': sites, 'focal_lamina': focal}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('graph', 'receptor-table', 'cable', 'output'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    args = parser.parse_args()
    data = extract(args.graph, args.receptor_table, args.cable)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
