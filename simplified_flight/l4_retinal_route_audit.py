"""Find exact direct and two-hop retinal paths to the previously observed L4."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .native_l2_feedback_sources import FLASH_RESULT
from .native_l2_flash_check import FlightVision, digest, screen
from .resident_ort_pilot import AdaptedFlightVision
from .tm2_flash_check import frame
from .vs_visual_population import Anatomy, GRAPH_ID


FEEDBACK_RESULT = 'b88f51f9115cf78cc258f4d55e3604d28b5cee63958de4c3bbf006a6f00c2217'
ANATOMICAL_EXAMPLE = 84489
SILIES = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3713415/#F3'


def pairs_summary(pairs):
    return {'pairs': len(pairs), 'contacts': sum(row[3] for row in pairs),
            'receptors': len({row[0] for row in pairs}),
            'l4': len({row[1] for row in pairs})}


def example_paths(anatomy, paths):
    # The fifth column is the number of contacts on the second edge. The
    # ranking is useful to pick exact witnesses, without assigning conductance.
    def priority(row):
        pre, relay, post, first, second = row
        same_column = anatomy.hexes[pre] is not None and anatomy.hexes[pre] == anatomy.hexes[post]
        return (-min(first[2], second[2]), -int(same_column), pre, relay, post)

    selected = {ANATOMICAL_EXAMPLE: []}
    for row in sorted(paths, key=priority):
        post = row[2]
        if post in selected and len(selected[post]) < 3:
            selected[post].append(row)
    return {'cohort_strongest': sorted(paths, key=priority)[:3],
            'example_l4': selected[ANATOMICAL_EXAMPLE]}


def census(anatomy, receptors, targets):
    direct = []
    two_hop = defaultdict(list)
    for post in sorted(targets):
        for relay, edge, count in anatomy.inputs(post):
            if relay in receptors:
                direct.append((relay, post, edge, count))
            if anatomy.kind[relay] == 'L2' or relay in anatomy.receptors or relay == post:
                continue
            family = anatomy.kind[relay] or '(untyped)'
            for pre, retinal_edge, retinal_count in anatomy.inputs(relay):
                if pre in receptors:
                    two_hop[family].append((pre, relay, post, (pre, retinal_edge, retinal_count),
                                            (relay, edge, count)))
    direct_targets = {row[1] for row in direct}
    relayed_targets = {row[2] for paths in two_hop.values() for row in paths}
    families = [
        {'relay_type': family, 'path_count': len(paths),
         'receptors': len({row[0] for row in paths}),
         'relays': len({row[1] for row in paths}),
         'l4': len({row[2] for row in paths}),
         'l4_without_direct_retinal_pair': len({row[2] for row in paths} - direct_targets),
         'examples': example_paths(anatomy, paths)}
        for family, paths in sorted(two_hop.items(), key=lambda item: (-len({row[2] for row in item[1]}), item[0]))
    ]
    return {'receptor_count': len(receptors), 'l4_count': len(targets),
            'direct': pairs_summary(direct), 'direct_pairs': direct,
            'l4_with_two_hop_without_l2': len(relayed_targets),
            'l4_with_either_without_l2': len(direct_targets | relayed_targets),
            'l4_with_neither_without_l2': len(targets - (direct_targets | relayed_targets)),
            'two_hop_by_relay_type': families}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'receptor-table', 'flash-parent', 'feedback-parent', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.feedback_parent / 'result.json'
    flash = args.flash_parent / 'result.json'
    if digest(source) != FEEDBACK_RESULT or digest(flash) != FLASH_RESULT:
        raise ValueError('different CUDA parents')
    source_record = json.loads(source.read_bytes())
    flash_record = json.loads(flash.read_bytes())
    feedback_traces = args.feedback_parent / 'traces.npz'
    flash_traces = args.flash_parent / 'traces.npz'
    if (source_record['graph_sha256'] != GRAPH_ID or flash_record['graph_sha256'] != GRAPH_ID or
            digest(feedback_traces) != source_record['traces_sha256'] or
            digest(flash_traces) != flash_record['traces_sha256']):
        raise ValueError('different traces or graph identity')
    with np.load(feedback_traces, allow_pickle=False) as recent, np.load(flash_traces, allow_pickle=False) as prior:
        l4 = set(recent['bodies'][recent['families'] == 'L4'].tolist())
        monitored = set(prior['bodies'][prior['families'] == 'R1\u2013R6'].tolist())
    if len(l4) != source_record['candidate_counts']['L4'] or len(monitored) != flash_record['counts']['R1\u2013R6']:
        raise ValueError('different observed cohorts')
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    projector = AdaptedFlightVision(vision, frame(0, .5), baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    if projector.metadata() != flash_record['projector']:
        raise ValueError('different flash exposure')
    drives = projector.project(screen(vision, 1.))[1]
    active = set(vision.body_ids[drives > 0.].tolist())
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    if (not monitored <= active <= anatomy.receptors.keys() or
            not all(anatomy.kind[body] == 'L4' for body in l4)):
        raise ValueError('different optical or anatomical cohorts')
    payload = {'schema': 'mukha.l4-retinal-route-audit.v1', 'scope': 'structural reachability only',
               'graph_sha256': GRAPH_ID, 'feedback_receipt_sha256': FEEDBACK_RESULT,
               'flash_receipt_sha256': FLASH_RESULT, 'program_sha256': digest(Path(__file__)),
               'independent_control': SILIES, 'l4_body_ids': sorted(l4),
               'flash_observed_receptors': census(anatomy, monitored, l4),
               'all_flash_driven_receptors': census(anatomy, active, l4)}
    tmp = args.output.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(args.output)


if __name__ == '__main__':
    main()
