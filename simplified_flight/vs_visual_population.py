"""Census of the incoming vertical-motion paths to MaleCNS VS body 10112."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from pyarrow.feather import read_table

from .flight_vision import BODY_IDS_SHA256, PATH_STATUS_SHA256, _receptors
from .t5_ct1_slice import GRAPH_FILES, GRAPH_ID
from .t5_vs_opponency import LPI_TO_VS, T5C_TO_LPI, T5D_TO_VS


VS = 10112
LPI_EXAMPLE = 30166
RELAY_TO_LAMINA = {
    'T4': {'Mi1': 'L1', 'Tm3': 'L1'},
    'T5': {'Tm1': 'L2', 'Tm2': 'L2', 'Tm4': 'L2', 'Tm9': 'L3'},
}


class Anatomy:
    def __init__(self, graph, receptor_table):
        for name, expected in GRAPH_FILES.items():
            with (graph / name).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                    raise ValueError(f'graph differs: {name}')
        retinal = _receptors(receptor_table, graph / 'body_ids.npy')
        self.receptors = {body: (side, h1, h2) for _, body, side, h1, h2 in retinal}
        self.sampler_hexes = set(self.receptors.values())
        self.ids, self.ptr, self.src, self.weights = [np.load(graph / name, mmap_mode='r', allow_pickle=False)
            for name in ('body_ids.npy', 'indptr.npy', 'indices.npy', 'synapse_counts.npy')]
        fields = ('bodyId', 'compact_index', 'type', 'instance', 'rootSide', 'assignedOlHex1', 'assignedOlHex2')
        columns = read_table(graph / 'nodes.feather', columns=fields).to_pydict()
        if (len(self.ids) != 167216 or len(self.src) != 25587572 or
                not np.array_equal(self.ids[columns['compact_index']], columns['bodyId'])):
            raise ValueError('annotation bodies differ from pinned incoming CSR')
        self.lookup = dict(zip(columns['bodyId'], columns['compact_index']))
        self.kind = dict(zip(columns['bodyId'], columns['type']))
        self.instance = dict(zip(columns['bodyId'], columns['instance']))
        self.side = {}
        self.hexes = {}
        for body, instance, root, h1, h2 in zip(*(columns[name] for name in fields if
                name in ('bodyId', 'instance', 'rootSide', 'assignedOlHex1', 'assignedOlHex2'))):
            suffix = instance[-1] if isinstance(instance, str) and instance.endswith(('_R', '_L')) else None
            side = suffix if root not in ('R', 'L') else root if suffix in (None, root) else None
            self.side[body] = side
            self.hexes[body] = ((side, int(h1), int(h2)) if side is not None and
                                h1 is not None and h2 is not None and
                                np.isfinite(h1) and np.isfinite(h2) else None)

    @lru_cache(maxsize=None)
    def inputs(self, body):
        row = self.lookup[body]
        return [(int(self.ids[self.src[edge]]), edge, int(self.weights[edge]))
                for edge in range(int(self.ptr[row]), int(self.ptr[row + 1]))]

    def verify_pair(self, pair):
        pre, post, contacts, edge = pair
        if (pre, edge, contacts) not in self.inputs(post):
            raise ValueError(f'original replay pair differs: {pair}')

    def typed(self, edges, family):
        return [row for row in edges if self.kind[row[0]] == family]

    def types(self, edges):
        pairs = Counter((self.kind[body] or '(untyped)', self.side[body] or '?') for body, _, _ in edges)
        weights = Counter()
        for body, _, count in edges:
            weights[self.kind[body] or '(untyped)', self.side[body] or '?'] += count
        return [{'family': label, 'side': side, 'pairs': pairs[label, side], 'contacts': weights[label, side]}
                for label, side in sorted(pairs)]

    @lru_cache(maxsize=None)
    def lamina_witnesses(self, relay, lamina_family):
        """Find actual same-eye canonical lamina inputs with assigned columns."""
        relay_hex = self.hexes[relay]
        side = self.side[relay]
        lamina = set()
        retinal = set()
        for body, _, _ in self.typed(self.inputs(relay), lamina_family):
            hex_col = self.hexes[body]
            if hex_col is None or hex_col[0] != side or (relay_hex is not None and relay_hex != hex_col):
                continue
            lamina.add(hex_col)
            if any(self.receptors.get(receptor) == hex_col for receptor, _, _ in self.inputs(body)):
                retinal.add(hex_col)
        return lamina, retinal

    def columns(self, motion_cell):
        side = self.side[motion_cell]
        mapping = RELAY_TO_LAMINA[self.kind[motion_cell][:2]]
        labels = set()
        lamina = set()
        retinal = set()
        for body, _, _ in self.inputs(motion_cell):
            family = self.kind[body]
            if family not in mapping or self.side[body] != side or side is None:
                continue
            if self.hexes[body] is not None:
                labels.add(self.hexes[body])
            upstream_lamina, upstream_retinal = self.lamina_witnesses(body, mapping[family])
            lamina.update(upstream_lamina)
            retinal.update(upstream_retinal)
        return {'subtype': self.kind[motion_cell], 'side': side,
                'own_annotated_hex': self.hexes[motion_cell],
                'relay_annotated_hexes': sorted(labels), 'matching_lamina_hexes': sorted(lamina),
                'same_hex_retina_chain': sorted(retinal)}


def coverage(edges, columns, sampler_hexes):
    pool = {body for body, _, _ in edges}
    totals = {'bodies': len(pool), 'pairs': len(edges), 'contacts': sum(count for _, _, count in edges),
              'own_annotated_hex_bodies': sum(columns[body]['own_annotated_hex'] is not None for body in pool),
              'body_sides': dict(Counter(columns[body]['side'] or '?' for body in sorted(pool)))}
    for field in ('relay_annotated_hexes', 'matching_lamina_hexes', 'same_hex_retina_chain'):
        known = {body for body in pool if columns[body][field]}
        union = set().union(*(set(columns[body][field]) for body in known))
        counts = [len(columns[body][field]) for body in known]
        totals[field] = {'bodies': len(known), 'contacts_onto_target_from_those_bodies':
                         sum(count for body, _, count in edges if body in known),
                         'unique_eye_hexes': sorted(union), 'unique_eye_hex_count': len(union),
                         'present_in_sampler_by_eye': dict(Counter(h[0] for h in sorted(union & sampler_hexes))),
                         'hexes_per_covered_body_min_max': [min(counts), max(counts)] if counts else None}
    return totals


def census(graph, receptor_table):
    anatomy = Anatomy(graph, receptor_table)
    for pair in (T5D_TO_VS, T5C_TO_LPI, LPI_TO_VS):
        anatomy.verify_pair(pair)
    all_vs = anatomy.inputs(VS)
    vs_lpi = anatomy.typed(all_vs, 'LPi34')
    lpi_nodes = [body for body, _, _ in vs_lpi]
    pools = {'T4d_to_VS': anatomy.typed(all_vs, 'T4d'), 'T5d_to_VS': anatomy.typed(all_vs, 'T5d'),
             'T4c_to_LPi34': [], 'T5c_to_LPi34': []}
    lpi = {}
    for body in lpi_nodes:
        inputs = anatomy.inputs(body)
        selected = {label: anatomy.typed(inputs, label) for label in ('T4c', 'T5c')}
        lpi[body] = {'types_sides_of_inputs': anatomy.types(inputs), 'typed_edges': selected}
        for label, edges in selected.items():
            pools[f'{label}_to_LPi34'].extend(edges)
    motion = {body: anatomy.columns(body) for body in sorted({e[0] for edges in pools.values() for e in edges})}
    group_coverage = {group: coverage(edges, motion, anatomy.sampler_hexes) for group, edges in pools.items()}
    lpi_contacts = sum(count for _, _, count in vs_lpi)
    focal_lpi_inputs = lpi[LPI_EXAMPLE]['typed_edges']
    focal_t5c_contacts = sum(count for _, _, count in focal_lpi_inputs['T5c'])
    sampled_distinct_cols = dict(Counter(h[0] for h in sorted(anatomy.sampler_hexes)))
    return {
        'schema': 'mukha.vs-10112-vertical-population-census.v1',
        'graph': {'id': GRAPH_ID, 'verified_file_sha256': {**GRAPH_FILES, 'body_ids.npy': BODY_IDS_SHA256},
                  'r16_supported_column_table_sha256': PATH_STATUS_SHA256,
                  'nodes': len(anatomy.ids), 'pairs': len(anatomy.src)},
        'edge_columns': ['presynaptic_body', 'csr_edge_index', 'contacts'],
        'vs': {'body': VS, 'instance': anatomy.instance[VS],
               'total_incoming_pairs': len(all_vs), 'total_incoming_contacts': sum(e[2] for e in all_vs),
               'type_and_side_counts': anatomy.types(all_vs), 'lpi34_edges': vs_lpi,
               't4d_edges': pools['T4d_to_VS'], 't5d_edges': pools['T5d_to_VS']},
        'lpi34_onto_vs': {'bodies': len(lpi), 'contacts': lpi_contacts, 'input_rows_by_body': lpi},
        'motion_group_column_coverage': group_coverage,
        'motion_body_column_support': motion,
        'original_replay': [
            {'pair_pre_post_count_csr': T5D_TO_VS, 'scope_contact_denominator': group_coverage['T5d_to_VS']['contacts'],
             'scope': 'VS incoming T5d'},
            {'pair_pre_post_count_csr': T5C_TO_LPI, 'scope_contact_denominator': focal_t5c_contacts,
             'scope': 'LPi34 30166 incoming T5c',
             'all_vs_lpi34_t5c_contacts': group_coverage['T5c_to_LPi34']['contacts']},
            {'pair_pre_post_count_csr': LPI_TO_VS, 'scope_contact_denominator': lpi_contacts,
             'scope': 'VS incoming LPi34'},
        ],
        'recording_limits': {
            'annotation': 'Only explicitly labeled cell subtypes and eye sides are used. Side comes from '
                          'rootSide if consistent with the instance suffix, otherwise the available suffix.',
            'chain': 'A candidate hex comes from a named relay or canonical linked lamina input on the same eye. '
                     'If relay has a hex, lamina must share it. Retina chain requires a direct retained link '
                     'from an accepted R1–R6 body explicitly supported at that lamina hex.',
            'relay_to_lamina_families': RELAY_TO_LAMINA,
            'sampler_distinct_annotated_cols_by_eye': sampled_distinct_cols,
            'inference': 'Candidate hexes support possible visual paths. They leave motion-cell receptive fields, '
                         'absolute eye angles, gain, receptive-field overlap, and contributions of other inputs unresolved.',
            'scaling': 'Contact-count fractions measure anatomical sampling. Retinotopic drive, synaptic strength, '
                       'release, LPi convergence and joint activation of T4/T5 can vary across the pool.',
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', required=True, type=Path)
    parser.add_argument('--receptor-table', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = census(args.graph, args.receptor_table)
    with args.output.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, separators=(',', ': '), ensure_ascii=False, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
