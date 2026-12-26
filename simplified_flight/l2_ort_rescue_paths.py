"""Count short chemical return paths under L2-only photoreceptor input."""

import argparse
from collections import defaultdict
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .flight_vision import FlightVision, _pinned_bytes
from .native_l2_flash_check import screen
from .resident_lamina_ort_check import EDGE_SHA
from .resident_ort_pilot import AdaptedFlightVision
from .t5_ct1_slice import GRAPH_FILES, GRAPH_ID
from .tm2_flash_check import frame
from .vs_visual_population import Anatomy


PARTNERS = ('Dm6', 'Dm15', 'Dm17', 'Dm19', 'Dm1', 'C2', 'C3', 'L4', 'Lai')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summarize(pairs):
    return {
        'partners': len({pre for pre, _, _, _ in pairs}),
        'target_l2': len({post for _, post, _, _ in pairs}),
        'return_pairs': len(pairs),
        'return_contacts': sum(contacts for _, _, contacts, _ in pairs),
    }


def run(graph, receptor_table, l2_edges, flash):
    anatomy = Anatomy(graph, receptor_table)
    vision = FlightVision.from_files(receptor_table, graph / 'body_ids.npy', author_vertical=True)
    projector = AdaptedFlightVision(vision, frame(0, .5), baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    report_path = flash / 'result.json'
    trace_path = flash / 'traces.npz'
    parent = json.loads(report_path.read_bytes())
    if (parent['graph_sha256'] != GRAPH_ID or parent['projector'] != projector.metadata() or
            parent['flash_ms'] != 20.0 or parent['traces_sha256'] != digest(trace_path)):
        raise ValueError('flash evidence or projection differs')
    with np.load(trace_path, allow_pickle=False) as saved:
        targets = set(map(int, saved['bodies'][saved['families'] == 'L2']))
    if len(targets) != parent['counts']['L2'] or any(anatomy.kind[body] != 'L2' for body in targets):
        raise ValueError('unexpected flash L2 population')

    _, dark = projector.project(screen(vision, 0.))
    _, light = projector.project(screen(vision, 1.))
    if not np.allclose(dark, -light, atol=1e-12, rtol=0):
        raise ValueError('flash projection is asymmetric')
    driven = set(map(int, vision.body_ids[np.abs(dark) > 1e-12]))
    rescued = {}
    raw = _pinned_bytes(l2_edges, EDGE_SHA['l2'])
    for row in csv.DictReader(StringIO(raw.decode('utf-8'))):
        pre, post, contacts, edge = (int(row[key]) for key in
                                    ('r16_body_id', 'l2_body_id', 'synapse_contacts', 'csr_edge_index'))
        if pre in driven:
            anatomy.verify_pair((pre, post, contacts, edge))
            if anatomy.kind[pre] != 'R1-R6' or anatomy.kind[post] != 'L2':
                raise ValueError('wrong cell types on a rescued input')
            rescued.setdefault(post, (pre, post, edge, contacts))
    if not targets <= rescued.keys():
        raise ValueError('a monitored L2 has no rescued input')

    incoming = defaultdict(list)
    for post in sorted(targets):
        for pre, edge, contacts in anatomy.inputs(post):
            incoming[anatomy.kind[pre]].append((pre, post, contacts, edge))
    result = {}
    for family in PARTNERS:
        pairs = incoming[family]
        source_legs = {}
        through_l1 = set()
        for partner in sorted({pre for pre, _, _, _ in pairs}):
            source_legs[partner] = [(src, partner, edge, n) for src, edge, n in anatomy.inputs(partner)
                                    if src in rescued]
            if any(any(src in rescued for src, _, _ in anatomy.inputs(l1))
                   for l1, _, _ in anatomy.typed(anatomy.inputs(partner), 'L1')):
                through_l1.add(partner)
        selected = [pair for pair in pairs if source_legs[pair[0]]]
        same_body = [pair for pair in selected if any(src == pair[1]
                     for src, _, _, _ in source_legs[pair[0]])]
        other_body = [pair for pair in selected if any(src != pair[1]
                      for src, _, _, _ in source_legs[pair[0]])]
        via_l1 = [pair for pair in pairs if pair[0] in through_l1]
        witness = None
        if selected:
            partner, target, contacts, edge = selected[0]
            feed = source_legs[partner][0]
            witness = [rescued[feed[0]], feed, (partner, target, edge, contacts)]
        result[family] = {
            'all_return_edges': summarize(pairs),
            'direct_l2_partner_l2': summarize(selected),
            'same_body_loop': summarize(same_body),
            'other_body_return': summarize(other_body),
            'via_l2_l1_partner_l2': summarize(via_l1),
            'union_direct_and_via_l1': summarize([pair for pair in pairs
                                                   if source_legs[pair[0]] or pair[0] in through_l1]),
            'witness_pre_post_csr_edge_contacts': witness,
        }
    return {
        'schema': 'mukha.l2-ort-rescue-anatomy.v1',
        'graph_sha256': GRAPH_ID,
        'graph_files': GRAPH_FILES,
        'ort_l2_pairs_sha256': EDGE_SHA['l2'],
        'flash_result_sha256': digest(report_path),
        'flash_traces_sha256': parent['traces_sha256'],
        'program_sha256': digest(Path(__file__)),
        'projector_identity': projector.metadata()['identity'],
        'drive_floor_mv': 1e-12,
        'drive_r16_count': len(driven),
        'rescued_l2_count': len(rescued),
        'target_l2_count': len(targets),
        'target_l2_bodies': sorted(targets),
        'partner_families': result,
        'scope': 'Conditional chemical reachability with only pinned R1-R6 to L2 input; no simulated efficacy or receptor sign',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph', 'receptor-table', 'l2-edges', 'flash', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph, args.receptor_table, args.l2_edges, args.flash)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
