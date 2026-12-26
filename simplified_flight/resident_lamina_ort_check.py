"""Acute CPU check of a graded Ort replacement on the pinned MaleCNS visual edges."""

import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import time

import numpy as np

from .lamina_ort import LaminaOrt
from .resident_pitch_check import (Cockpit, CpuCircuit, EmbodiedFlight, FlightVision,
                                   LAMINA_RECEPTORS, LAMINA_TARGETS, PitchBench)


EDGE_SHA = {
    'l1': 'bbccbccc6cfe565852ac637351a7b159ca072961c470effb925067d63267ead1',
    'l2': '672e890cf2a4f7bd74b994860dc57870f9812244ccb33b9b0db440ab9988a89f',
}
TICKS, SPLIT = 56, 10
CONTRAST_GAIN = .10
PARAMETERS = {'release_tau_ms': 2., 'receptor_tau_ms': 4., 'rise_mv': 2.,
              'chloride_mv': -80., 'max_rate_per_contact_ms': .0001}


def route_edges(ctx, tables, apl_boundary):
    records, counts = [], {}
    for cell, path in tables.items():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != EDGE_SHA[cell]:
            raise ValueError(f'Wrong anatomical table: {cell}')
        batch = [tuple(int(row[key]) for key in ('csr_edge_index', 'r16_graph_index',
                 f'{cell}_graph_index', 'synapse_contacts', 'r16_body_id', f'{cell}_body_id'))
                 for row in csv.DictReader(StringIO(raw.decode('utf-8'), newline=''))]
        records.extend(batch)
        counts[cell] = {'edges': len(batch), 'contacts': sum(row[3] for row in batch)}
    edge, pre, post, n, pre_body, post_body = np.asarray(records, dtype=np.int64).T
    ids, col, row = ctx['ids'], ctx['col'], ctx['row']
    if (len(np.unique(edge)) != len(edge) or np.any((edge < 0) | (edge >= len(col))) or
            np.any((pre < 0) | (pre >= len(ids))) or np.any((post < 0) | (post >= len(ids))) or
            np.intersect1d(edge, ctx['pairs']['edge_ids']).size or np.intersect1d(edge, apl_boundary).size or
            not np.array_equal(col[edge], pre) or
            not np.array_equal(np.searchsorted(row[1:], edge, side='right'), post) or
            not np.array_equal(ids[pre], pre_body) or not np.array_equal(ids[post], post_body) or
            not np.array_equal(ctx['counts'][edge], n) or not np.array_equal(ctx['weight'][edge], n * .02)):
        raise ValueError('Ort pair ownership or graph identity differs')
    return edge, pre, post, n, counts


def eye_contrast(args):
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True)
    views = [EmbodiedFlight(PitchBench(math.radians(angle)), body, None, (5., 3.)).eyes
             for angle in (-12, 12)]
    indices, baseline = vision.project(views[0])
    _, stimulus = vision.project(views[1])
    return vision, indices, CONTRAST_GAIN * (stimulus - baseline)


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    clock = time.monotonic()
    vision, indices, contrast = eye_contrast(args)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    with np.load(args.boundary_dir / 'apl_full_graph_cutover_mapping.npz', allow_pickle=False) as mapping:
        apl_edges = mapping['edge_id']
    edge, pre, post, counts, anatomy = route_edges(ctx, {'l1': args.l1_edges, 'l2': args.l2_edges}, apl_edges)
    body_ids = ctx['ids']
    lookup = {int(body): i for i, body in enumerate(body_ids)}
    receptors = np.asarray([lookup[body] for body in LAMINA_RECEPTORS])
    targets = np.asarray([lookup[body] for body in LAMINA_TARGETS])
    ctx['weight'][edge] = 0.
    circuit = CpuCircuit(ctx, args.boundary_dir)
    ref = circuit.reference
    if np.any(ref.cutover.matrix.data[edge] != 0.):
        raise RuntimeError('An Ort pair still has an ordinary CSR contribution')
    del ctx
    ort = LaminaOrt(pre, post, counts, dt_ms=ref.dt, delay_ticks=ref.delay,
                    baseline_pre_mv=ref.rest, release_midpoint_mv=ref.rest, **PARAMETERS)
    source, target = ort.source_indices, ort.target_indices
    selected = np.searchsorted(target, targets)
    if np.any(selected >= len(target)) or not np.array_equal(target[selected], targets):
        raise ValueError('Observed targets are absent from the graded route')
    tonic_kick = ort.baseline_delta_mv(np.full(len(target), ref.rest))
    baseline_g = ort.baseline_conductance_rate_per_ms[selected]
    drive = np.zeros(len(body_ids))
    drive[indices] = contrast
    # A fixed background input balances tonic chloride only at the nominal rest.
    # The gated arm removes the conductance and its matching background together.
    expected = np.array([np.dot(counts[post == cell], drive[pre[post == cell]]) for cell in targets])
    if np.any(np.abs(expected) < 1e-6) or ref.delay <= SPLIT:
        raise ValueError('Eye contrast or chosen split cannot distinguish the route')

    initial_ref, initial_ort = ref.checkpoint(), ort.checkpoint()
    fields = ('receptor_mv', 'receptor_spikes', 'target_mv', 'target_spikes', 'g_per_ms')

    def observe(start, end, enabled):
        trace = {key: [] for key in fields}

        def finish(tick, voltage, allowed):
            kick = ort.advance(tick, voltage[source], voltage[target])
            if enabled:
                selected_allowed = allowed[target]
                voltage[target[selected_allowed]] += (kick - tonic_kick)[selected_allowed]

        for tick in range(start, end):
            if ref.tick != tick:
                raise RuntimeError('Absolute model time drifted')
            row = ref.step(drive, circuit.zero_apl, 0, graded_point=finish)
            trace['receptor_mv'].append(row['point_voltage'][receptors])
            trace['receptor_spikes'].append(row['spikes'][source])
            trace['target_mv'].append(row['point_voltage'][targets])
            trace['target_spikes'].append(row['spikes'][targets])
            trace['g_per_ms'].append(ort.conductance_rate_per_ms[selected])
        return {key: np.asarray(value) for key, value in trace.items()}

    def join(left, right):
        return {key: np.concatenate((left[key], right[key])) for key in fields}

    prefix = observe(0, SPLIT, True)
    point, graded = ref.checkpoint(), ort.checkpoint()
    queued = np.count_nonzero(np.ptp(graded.history, axis=0))
    suffix = observe(SPLIT, TICKS, True)
    end_point, end_graded = ref.checkpoint(), ort.checkpoint()
    ref.restore(point)
    ort.restore(graded)
    resumed = observe(SPLIT, TICKS, True)

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(value, b[key]) for key, value in a.items())
        if isinstance(a, np.ndarray):
            return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        return a == b

    final_graded = ort.checkpoint()
    state_fields = ('release', 'history', 'conductance', 'tick', 'config_sha256')
    restarted = (same(suffix, resumed) and same(end_point, ref.checkpoint()) and
                 all(same(getattr(end_graded, key), getattr(final_graded, key)) for key in state_fields))
    ref.restore(initial_ref)
    ort.restore(initial_ort)
    cut = observe(0, TICKS, False)
    intact = join(prefix, suffix)
    g = intact['g_per_ms'] - baseline_g
    delta = intact['target_mv'] - cut['target_mv']
    arrival = np.abs(g) > 1e-12
    first = [int(np.flatnonzero(mask)[0]) if mask.any() else None for mask in arrival.T]
    signed = ((np.sign(g[ref.delay]) == np.sign(expected)).all() and
              (np.sign(delta[ref.delay]) == -np.sign(expected)).all() and
              (np.abs(delta[ref.delay]) > 1e-10).all())
    subthreshold = not bool(intact['receptor_spikes'].any() or cut['receptor_spikes'].any())
    same_receptor_input = same(intact['receptor_mv'], cut['receptor_mv'])
    pass_gate = (first == [ref.delay] * len(targets) and np.array_equal(delta[:ref.delay],
                 np.zeros_like(delta[:ref.delay])) and signed and subthreshold and same_receptor_input and
                 queued > 0 and restarted)

    trace = args.output / 'pitch_traces.npz'
    np.savez_compressed(trace, **{f'{arm}_{key}': value for arm, data in [('intact', intact), ('cut', cut)]
                                for key, value in data.items()},
                        receptor_spikes_body_ids=body_ids[source], drive_receptor_mv_per_tick=drive[receptors])
    result = {'scope': 'acute_full_graph_graded_ort_cockpit', 'backend': 'cpu', 'apl': 'on',
              'graph_sha256': GRAPH_ID, 'graph_nodes': len(body_ids), 'graph_pairs': ref.cutover.matrix.nnz,
              'anatomy': anatomy, 'edge_table_sha256': EDGE_SHA, 'removed_ordinary_edges': len(edge),
              'ort_config_sha256': ort.config_sha256, 'ort_parameters_hypothesis': PARAMETERS,
              'baseline_pre_mv': ref.rest, 'baseline_g_per_ms': baseline_g.tolist(),
              'dt_ms': ref.dt, 'ticks': TICKS, 'delay_ticks': ref.delay, 'split_tick': SPLIT,
              'restore_pending_sources': int(queued), 'restore_replay_in_place_bitwise': restarted,
              'source_bodies': len(source), 'target_bodies': len(target),
              'observed_receptors': LAMINA_RECEPTORS, 'observed_targets_l1_l2': LAMINA_TARGETS,
              'contrast_gain': CONTRAST_GAIN, 'held_pitch_deg': [-12, 12], 'vision_identity': vision.identity,
              'source_spikes': {'intact': int(intact['receptor_spikes'].sum()), 'cut': int(cut['receptor_spikes'].sum())},
              'matched_observed_receptor_voltage_bitwise': same_receptor_input,
              'weighted_input_by_target': expected.tolist(), 'first_conductance_difference_tick': first,
              'target_delta_mv_at_delay': delta[ref.delay].tolist(), 'target_delta_mv_at_end': delta[-1].tolist(),
              'signed_effect': bool(signed), 'engineering_pass': bool(pass_gate), 'physiological_acceptance': False,
              'induction': False, 'learning_tested': False, 'retention_tested': False,
              'trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(), 'wall_s': time.monotonic()-clock}
    (args.output / 'pitch_result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'body', 'asset-manifest',
                 'receptor-table', 'l1-edges', 'l2-edges', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result['engineering_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
