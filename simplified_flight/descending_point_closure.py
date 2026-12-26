"""Whole-graph, first-spike recruitment envelope for fixed MaleCNS point paths.

The declared sources may spike externally with minimum ISI 22. Every other
cell starts at rest, with empty queues and no external drive. This computes a
least monotone closure of possibly recruited bodies, not a dynamical replay.
"""
import argparse
from decimal import Decimal, localcontext
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from remote_work.hige_order_20261106.male_cns_candidate_bundle_20261122.male_cns_artificial_profile_20261122 import (
    APL, GRAPH_FILES, GRAPH_ID, PAIRS_SHA, file_sha, require_sha,
)


MANIFEST_SHA = 'b30e21078c0479ac288e7f9d3b7cb2c9eb76aa3b9707f3a2b9fa6a92bb822ef3'
NODES_SHA = '48c7e4acadf9619d83f08b31bb2062b7a9f0a5fa86429ff968aea066ced57f3f'
GROUPS = {'DNp22': (11872, 12306), 'DNp20': (10059, 10162), 'DNp07': (11513, 11704)}
MONITOR = (800809, 805847, 800549, 821195, 802085, 817309, 800551, 800073, 904246,
           10065, 515575, 10264, 12569)
MOTORS = (804257, 815678, 810098, 821635, 827188, 1050031705)
SENSORY = 2403
ISI = 22


def envelope():
    # h(j) = 0.02/3 * (a**j - b**j), j >= 1, in prepared mV/contact.
    # h is unimodal. Split a finite train at any gap beyond ISI: move the
    # younger block one tick older if its endpoint is before the peak, or the
    # older block one tick younger otherwise. This reduces that gap without
    # reducing any contribution or changing any other gap. Pack all gaps, then
    # add positive older spikes and check the ISI possible youngest phases.
    with localcontext() as ctx:
        ctx.prec = 70
        a, b = Decimal('-.005').exp(), Decimal('-.02').exp()
        weights = [Decimal('.02') / 3 * (a**age / (1 - a**ISI) - b**age / (1 - b**ISI))
                   for age in range(1, ISI + 1)]
        peak = max(weights)
        below = int(Decimal(7) // peak)
        assert below * peak < 7 < (below + 1) * peak
        return {'contacts_for_strict_eligibility': below + 1, 'min_isi_ticks': ISI,
                'kernel_phase_ticks': weights.index(peak) + 1, 'peak_mv_per_contact': float(peak),
                'lower_contact_peak_mv': float(below * peak),
                'first_eligible_contact_peak_mv': float((below + 1) * peak)}


class PointGraph:
    def __init__(self, graph, pairs, *, check_descending_annotations=True):
        self.ids, self.rows, self.cols, self.counts = (
            np.load(require(graph / name, digest), mmap_mode='r', allow_pickle=False)
            for name, digest in GRAPH_FILES.items()
        )
        n, m = len(self.ids), len(self.cols)
        if (n, m) != (167216, 25587572) or self.rows.shape != (n + 1,) or self.counts.shape != (m,):
            raise ValueError('Pinned MaleCNS dimensions differ')
        if tuple(self.ids[APL]) != (10540, 10977) or self.ids[SENSORY] != 12569:
            raise ValueError('Pinned APL or sensory identities differ')
        # Other assays can bind their own annotated seed roster against these
        # exact arrays, including the byte-identical public CSR rebuild.
        if check_descending_annotations:
            self.check_descending_annotations(graph)

        with np.load(require(pairs, PAIRS_SHA), allow_pickle=False) as data:
            self.selected = data['edge_ids']
            self.units = data['selected_contacts']
            if (self.selected.shape != (1692,) or self.units.shape != self.selected.shape
                    or np.any(np.diff(self.selected) <= 0) or int(np.sum(self.units)) != 23336
                    or not np.array_equal(data['total_contacts'], self.counts[self.selected])
                    or np.any(self.units > self.counts[self.selected])):
                raise ValueError('Pinned trainable mask differs')
        # One exact outgoing index; its data are positions in the original CSR.
        matrix = csr_matrix((np.arange(m, dtype=np.int32), self.cols, self.rows), shape=(n, n))
        if not matrix.has_canonical_format:
            raise ValueError('Expected unique sorted official CSR rows')
        self.outgoing = matrix.tocsc()
        self.ordinary = ~np.isin(np.arange(n), APL)
        self.threshold = envelope()

    def check_descending_annotations(self, graph):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.feather as feather

        manifest = json.loads(require(graph / 'manifest.json', MANIFEST_SHA).read_bytes())
        if any(manifest['files'][name]['sha256'] != digest for name, digest in
               {**GRAPH_FILES, 'nodes.feather': NODES_SHA}.items()):
            raise ValueError('Candidate manifest differs from the accepted graph')
        table = feather.read_table(require(graph / 'nodes.feather', NODES_SHA), memory_map=True,
                                   columns=['type', 'somaSide', 'bodyId', 'compact_index'])
        selected = table.filter(pc.is_in(table['type'], value_set=pa.array(list(GROUPS))))
        self.identities = {name: {} for name in GROUPS}
        for item in selected.to_pylist():
            if (item['somaSide'] in self.identities[item['type']]
                    or self.ids[item['compact_index']] != item['bodyId']):
                raise ValueError('Unexpected candidate DN annotation')
            self.identities[item['type']][item['somaSide']] = item['bodyId']
        if any((values.get('R'), values.get('L')) != GROUPS[name] for name, values in self.identities.items()):
            raise ValueError('Pinned right/left source mappings differ')

    def index(self, body):
        index = int(np.searchsorted(self.ids, body))
        if index == len(self.ids) or self.ids[index] != body:
            raise ValueError(f'MaleCNS body {body} is absent')
        return index

    def contact_counts(self, edges, selected_upper):
        counts = self.counts[edges].astype(np.int64)
        if selected_upper:
            return counts
        positions = np.searchsorted(self.selected, edges)
        inside = np.flatnonzero(positions < len(self.selected))
        match = inside[self.selected[positions[inside]] == edges[inside]]
        counts[match] -= self.units[positions[match]]
        return counts

    def inputs(self, index, level, cutoff, selected_upper):
        edges = np.arange(self.rows[index], self.rows[index + 1], dtype=np.int64)
        pre = self.cols[edges]
        active = (level[pre] >= 0) & (level[pre] < cutoff) & self.ordinary[pre]
        edges, pre = edges[active], pre[active]
        contacts = self.contact_counts(edges, selected_upper)
        rows = [{'body': int(self.ids[src]), 'recruitment_round': int(level[src]), 'edge': int(edge),
                 'eligible_contacts': int(weight)}
                for src, edge, weight in zip(pre, edges, contacts, strict=True) if weight]
        return sorted(rows, key=lambda item: (-item['eligible_contacts'], item['body']))

    def arrivals(self, frontier, selected_upper, totals, reached_selected):
        for start in range(0, len(frontier), 1024):
            batch = frontier[start:start + 1024]
            starts, stops = self.outgoing.indptr[batch], self.outgoing.indptr[batch + 1]
            lengths = stops - starts
            running = np.cumsum(lengths, dtype=np.int64)
            offsets = np.repeat(stops - running, lengths) + np.arange(running[-1])
            targets = self.outgoing.indices[offsets]
            keep = self.ordinary[targets]
            edges = self.outgoing.data[offsets][keep]
            reached_selected.update(np.intersect1d(edges, self.selected, assume_unique=True).tolist())
            np.add.at(totals, targets[keep], self.contact_counts(edges, selected_upper))

    def bounds(self, sources, prior_levels, selected_upper=False, *, monitor=MONITOR):
        level = np.full(len(self.ids), -1, dtype=np.int32)
        totals = np.zeros(len(self.ids), dtype=np.int64)
        incoming_by_round = {}
        frontier = np.array([self.index(body) for body in sources], dtype=np.int64)
        level[frontier] = 0
        reached_selected = set()
        cut = self.threshold['contacts_for_strict_eligibility']
        first_direct = None

        while frontier.size:
            self.arrivals(frontier, selected_upper, totals, reached_selected)
            if first_direct is None:
                first_direct = totals.copy()
            generation = len(incoming_by_round) + 1
            frontier = np.flatnonzero((level < 0) & self.ordinary & (totals >= cut))
            if frontier.size:
                level[frontier] = generation
                incoming_by_round[generation] = {
                    'round': generation, 'count': len(frontier),
                    'first_64_by_body_id_with_eligible_contacts_at_entry': [
                        (int(self.ids[i]), int(totals[i])) for i in frontier[:64]],
                    'minimum_eligible_contacts': int(totals[frontier].min()),
                }

        # A self-input could not have recruited its own source. It is included
        # in the fixed point for graph propagation, and excluded in first-spike
        # input rows by strictly earlier recruitment round.
        def read_target(body):
            i = self.index(body)
            entered = int(level[i])
            support = self.inputs(i, level, len(incoming_by_round) + 1, selected_upper)
            first_support = self.inputs(i, level, entered, selected_upper) if entered > 0 else []
            from_others = sum(item['eligible_contacts'] for item in support if item['body'] != body)
            return {'recruitment_round': entered if entered >= 0 else None,
                    'direct_seed_contacts': int(first_direct[i]),
                    'final_incoming_contacts_excluding_same_body': from_others,
                    'final_voltage_upper_mv_excluding_same_body': from_others * self.threshold['peak_mv_per_contact'],
                    'contacts_available_when_recruited': sum(item['eligible_contacts'] for item in first_support)
                    if entered > 0 else None,
                    'first_recruitment_inputs': first_support, 'final_eligible_inputs': support}

        unique = np.empty(0, dtype=np.int64)
        if prior_levels:
            prior_union = np.logical_or.reduce(prior_levels)
            unique = np.flatnonzero((level > 0) & ~prior_union)
            unique = unique[np.argsort(level[unique], kind='stable')]
        top_direct = np.argsort(-first_direct, kind='stable')[:5]
        receipt = {'sources': list(sources),
                'recruit_count_excluding_seeds': int(np.count_nonzero(level > 0)),
                'rounds': list(incoming_by_round.values()),
                'top_direct': [{'body': int(self.ids[i]), 'contacts': int(first_direct[i])} for i in top_direct],
                'selected_edges_reached': sorted(reached_selected),
                'sensory_exception_reached': bool(level[SENSORY] >= 0),
                'motors': {str(body): read_target(body) for body in MOTORS},
                'named_relays': {str(body): read_target(body) for body in monitor},
                'joint_only_count': len(unique),
                'first_16_joint_only_recruitments': {str(self.ids[i]): read_target(self.ids[i])
                                                      for i in unique[:16]}}
        return receipt, level >= 0


def require(path, digest):
    require_sha(path, digest, 'input')
    return path


def analyse(graph, pairs):
    owner = PointGraph(graph, pairs)
    cases = {}
    admitted = {}
    print('Pinned graph and reverse index available', flush=True)
    for size in range(1, len(GROUPS) + 1):
        for families in itertools.combinations(GROUPS, size):
            label = '+'.join(families)
            seeds = tuple(body for family in families for body in GROUPS[family])
            prior = [admitted[group] for group in itertools.combinations(families, size - 1)] if size > 1 else []
            ordinary, admitted[families] = owner.bounds(seeds, prior)
            case = {'ordinary_fixed_residual': ordinary, 'no_selected_edges_touched_by_ordinary_closure': True}
            if ordinary['selected_edges_reached']:
                upper, _ = owner.bounds(seeds, [], selected_upper=True)
                case.update(selected_contact_upper=upper, no_selected_edges_touched_by_ordinary_closure=False)
            cases[label] = case
            print(label, ordinary['recruit_count_excluding_seeds'], flush=True)
    return {
        'scope': 'global_monotone_first_spike_ceiling_from_rest_for_fixed_malecns_point_paths',
        'source_sha256': file_sha(Path(__file__)), 'graph_id': GRAPH_ID, 'graph_manifest_sha256': MANIFEST_SHA,
        'graph_nodes': len(owner.ids), 'graph_pairs': len(owner.cols), 'nodes_sha256': NODES_SHA,
        'selected_pairs_sha256': PAIRS_SHA, 'declared_source_identities': owner.identities,
        'envelope': owner.threshold, 'cases': cases,
        'assumptions': ['rest -52 mV, strict threshold -45 mV; dt .1 ms, tau_m 20 ms, tau_s 5 ms',
                        'externally spiking exact sources, every source capped at one spike per 22 ticks',
                        'no other external input, initial trace or pending arrivals; APL is not a point source',
                        'APL inhibitory output omitted for upper bound; no graded or electrical excitatory paths',
                        'fixed positive contact weight 0.02; ordinary residual subtracts selected contacts',
                        'when reached, selected-contact upper counts each selected contact at maximal unit '
                        'release per source spike, matching the default nonnegative m and r in [0,1]',
                        'the sensory exception 12569 cannot invalidate this result when it lies outside closure'],
        'interpretation': 'Exclusion is decisive for the stated model and inputs. A retained cell is eligible '
                          'under independent maximum trains, without a predicted spike, latency, or physiological response.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = analyse(args.graph, args.pairs)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print({case: value['ordinary_fixed_residual']['recruit_count_excluding_seeds']
           for case, value in result['cases'].items()}, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
