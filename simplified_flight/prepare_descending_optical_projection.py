"""Export MaleCNS relay inputs supported by the frozen right-eye projection."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from pyarrow.feather import read_table

from .flight_vision import BODY_IDS_SHA256
from .t5_ct1_slice import GRAPH_FILES, GRAPH_ID
from .vs_population_check import CENSUS_SHA, population


RELAY_FAMILIES = {
    11117: (('T4d', 'T5d'), 'LPi34', ('T4c', 'T5c')),
    40829: (('T4c', 'T5c'), 'LPi43', ('T4d', 'T5d')),
}
CONVERGENCE_FAMILIES = {
    **RELAY_FAMILIES,
    11696: RELAY_FAMILIES[40829],  # LPT26
    12973: RELAY_FAMILIES[11117],  # LPT30
    11077: RELAY_FAMILIES[40829],  # vCal3
    64618: RELAY_FAMILIES[40829],  # An additional LLPC2
}
NODES_SHA = '48c7e4acadf9619d83f08b31bb2062b7a9f0a5fa86429ff968aea066ced57f3f'


def extract(graph, census_path, *, relay_families=RELAY_FAMILIES):
    raw = census_path.read_bytes()
    if sha256(raw).hexdigest() != CENSUS_SHA:
        raise ValueError('wrong VS population census')
    census = json.loads(raw)
    if census['graph']['id'] != GRAPH_ID:
        raise ValueError('VS census belongs to a different MaleCNS graph')

    graph_files = {**GRAPH_FILES, 'body_ids.npy': BODY_IDS_SHA256}
    for name, digest in {**graph_files, 'nodes.feather': NODES_SHA}.items():
        with (graph / name).open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'wrong MaleCNS input {name}')
    ids, ptr, src, counts = (
        np.load(graph / name, mmap_mode='r', allow_pickle=False)
        for name in ('body_ids.npy', 'indptr.npy', 'indices.npy', 'synapse_counts.npy')
    )
    annotations = read_table(graph / 'nodes.feather', columns=['bodyId', 'compact_index', 'type'])
    bodies = annotations['bodyId'].to_pylist()
    indices = annotations['compact_index'].to_pylist()
    if not np.array_equal(ids[indices], bodies):
        raise ValueError('MaleCNS annotations and CSR body IDs disagree')
    row_index = dict(zip(bodies, indices, strict=True))
    cell_type = dict(zip(bodies, annotations['type'].to_pylist(), strict=True))

    def incoming(target, families):
        row = row_index[target]
        selected = []
        for edge in range(int(ptr[row]), int(ptr[row + 1])):
            source = int(ids[src[edge]])
            if cell_type[source] in families:
                selected.append([source, target, int(counts[edge]), edge])
        return selected

    direct, lpi_outputs, lpi_inputs = [], [], []
    for target, (direct_families, lpi_family, opponent_families) in relay_families.items():
        direct.extend(incoming(target, direct_families))
        outputs = incoming(target, (lpi_family,))
        lpi_outputs.extend(outputs)
        for lpi, _, _, _ in outputs:
            lpi_inputs.extend(incoming(lpi, opponent_families))

    meta = census['motion_body_column_support']
    body_order = [int(body) for body in meta]
    if any(cell_type[body] != meta[str(body)]['subtype'] for body in body_order):
        raise ValueError('VS census motion types disagree with MaleCNS annotations')
    # The pair selector only needs the positions present in the census. Rays
    # absent from every per-body support set cannot contribute to a pair.
    hexes = sorted({tuple(cell[1:]) for record in meta.values()
                    for cell in record['same_hex_retina_chain'] if cell[0] == 'R'})
    _, scatter, *_ = population(census, hexes)
    supported = [body for body, count in zip(body_order, scatter.getnnz(axis=1), strict=True) if count]
    support = {'motion_body_order': body_order, 'supported_motion_bodies': supported}
    support_bytes = json.dumps(support, separators=(',', ':'), sort_keys=True).encode('ascii')

    return {
        'schema': 'mukha.descending-optical-projection.v1',
        'graph_sha256': GRAPH_ID,
        'vs_census_sha256': CENSUS_SHA,
        'population_support_sha256': sha256(support_bytes).hexdigest(),
        **support,
        'row_columns': ['source', 'target', 'count', 'edge'],
        'relay_order': list(relay_families),
        'direct_rows': direct,
        'opponent_lpi_to_relay_rows': lpi_outputs,
        'opponent_motion_to_lpi_rows': lpi_inputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--census', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--convergence', action='store_true')
    args = parser.parse_args()
    relays = CONVERGENCE_FAMILIES if args.convergence else RELAY_FAMILIES
    result = extract(args.graph, args.census, relay_families=relays)
    args.output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
