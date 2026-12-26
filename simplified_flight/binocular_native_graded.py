"""Test three graded T5–LPi–VS replacements on the full pinned CUDA graph."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .binocular_native_replay import EXPOSURES, FLOOR_MV, HOLD, compare, first_true, observe, read_inputs
from .native_t5_check import read_bytes, same_bytes
from .resident_ort_pilot import GradedProjection, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES, compact_indices
from .t5_vs_opponency import (ACH_MAX_RATE_PER_CONTACT_MS, ACH_REVERSAL_MV, GLUCL_MAX_RATE_PER_CONTACT_MS,
                              GLUCL_REVERSAL_MV, LPI_TO_VS, T5C_TO_LPI, T5D_TO_VS)


STOCK_SHA = 'cbb801ac774f586ae9bdfaadccc447c74dbcc734473de14e07a9a85cc680b584'
ACTIVE_REPEAT_EXPOSURE = 30
ORACLE_TOLERANCE_MV = 2e-10
ROUTES = {'T5d_VS': (T5D_TO_VS, ACH_REVERSAL_MV, ACH_MAX_RATE_PER_CONTACT_MS),
          'T5c_LPi': (T5C_TO_LPI, ACH_REVERSAL_MV, ACH_MAX_RATE_PER_CONTACT_MS),
          'LPi_VS': (LPI_TO_VS, GLUCL_REVERSAL_MV, GLUCL_MAX_RATE_PER_CONTACT_MS)}


def pinned_replacements(ctx):
    for (pre, post, count, edge), _, _ in ROUTES.values():
        source, target = compact_indices(ctx['ids'], (pre, post))
        if (not ctx['row'][target] <= edge < ctx['row'][target + 1]
                or ctx['col'][edge] != source or ctx['counts'][edge] != count or not ctx['weight'][edge]):
            raise ValueError(f'identities, ownership or contact count differ for CSR pair {edge}')
    return tuple(GradedProjection(name, (pair[:3],), reversal, max_rate_per_contact_ms=rate)
                 for name, (pair, reversal, rate) in ROUTES.items())


def native_oracle(circuit, source_traces, bodies, held):
    """Replay the candidate contributions against observed ordinary synaptic state."""
    ref = circuit.reference
    ids = (T5C_TO_LPI[0], T5D_TO_VS[0], LPI_TO_VS[0], T5D_TO_VS[1])
    columns = [bodies.index(body) for body in ids]
    targets = list(compact_indices(circuit.body_ids, ids[2:]))
    for other in (circuit.ort, circuit.tm2, circuit.t5):
        if np.isin(other.target_indices, targets).any():
            raise RuntimeError('oracle target has an additional graded input')
    if source_traces['spikes'][:, columns].any():
        return {'applicable': False, 'reason': 'point reset prevents the subthreshold reconstruction'}
    if np.any(ref.point_voltage[targets] != ref.rest):
        raise RuntimeError('oracle requires the declared reference start')
    volts = source_traces['point_voltage'][:, columns]
    synapses = source_traces['point_synapse'][:, columns]
    prev_v = np.vstack((np.full(len(columns), ref.rest), volts[:-1]))
    prev_syn = np.vstack((np.zeros(len(columns)), synapses[:-1]))
    prepared = ref.rest + ref.a * (prev_v - ref.rest) + ref.c * prev_syn
    owners = circuit._candidates
    snapshots = {name: owner.checkpoint() for name, owner in owners.items()}
    kicks = circuit._candidate_tonic
    predicted = np.empty_like(volts[:, 2:])
    try:
        for tick, (t5c, t5d, lpi, vs) in enumerate(prepared):
            g_lpi_vs = owners['LPi_VS'].advance(tick, [ref.rest if held else lpi], [vs])[0]
            g_t5c_lpi = owners['T5c_LPi'].advance(tick, [t5c], [lpi])[0]
            g_t5d_vs = owners['T5d_VS'].advance(tick, [t5d], [vs])[0]
            predicted[tick] = (lpi + (g_t5c_lpi - kicks['T5c_LPi'][0]),
                               vs + (g_lpi_vs - kicks['LPi_VS'][0]) + (g_t5d_vs - kicks['T5d_VS'][0]))
    finally:
        for name, owner in owners.items():
            owner.restore(snapshots[name])
    errors = np.abs(predicted - volts[:, 2:])
    first = np.argwhere(errors > ORACLE_TOLERANCE_MV)
    mismatch = None
    if first.size:
        row, col = map(int, first[0])
        mismatch = {'replay_tick': row, 'body': ids[col + 2], 'expected_mv': float(predicted[row, col]),
                    'observed_mv': float(volts[row, col + 2])}
    return {'applicable': True, 'max_abs_error_mv': errors.max(axis=0).tolist(), 'first_mismatch': mismatch}


def joined(parts):
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def measure(delta, origin):
    first = first_true(np.abs(delta) > FLOOR_MV)
    return {'min_mv': float(delta.min()), 'max_mv': float(delta.max()), 'mean_mv': float(delta.mean()),
            'first_physical_tick': None if first is None else origin + first}


def run(args):
    upstream, t5, projector, sequences, ticks, metadata = read_inputs(args)
    stock = json.loads(read_bytes(args.stock, STOCK_SHA))
    if (stock['graph_sha256'] != t5['graph_sha256'] or not stock['checkpoint_replay_bitwise']
            or stock['traces_sha256'] != '6e4909952e5c91a09ef1dc50caf04bba9f0f67b493aa3f41fc96c327ef8241ef'
            or stock['capture_trace_sha256'] != metadata['capture_trace_sha256']
            or stock['monitor_groups'] != json.loads(json.dumps(metadata['monitor_groups']))):
        raise ValueError('the stock replay is not the matched reference')
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    clock = perf_counter()
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    specs = pinned_replacements(ctx)
    replacements = {'pairs': ROUTES, 'stock_result_sha256': STOCK_SHA}
    if args.preflight:
        print(json.dumps({'preflight': True, **metadata, **replacements}, allow_nan=False), flush=True)
        return

    import torch

    gpu = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or gpu != 'NVIDIA GeForce RTX 3060' or GRAPH_ID != t5['graph_sha256']:
        raise RuntimeError('expected one RTX 3060 and the pinned full MaleCNS graph')
    groups = metadata['monitor_groups']
    bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
    onset = metadata['first_changed_exposure']
    if not onset < ACTIVE_REPEAT_EXPOSURE < EXPOSURES - 1:
        raise ValueError('active checkpoint lies outside the forked exposure window')
    edge_ids = [pair[3] for pair, _, _ in ROUTES.values()]
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                    additional_ort_projections=upstream['l3_ort_projections'],
                                    tm2_projections=upstream['medulla_projections'], t5_projections=t5['t5_route'],
                                    candidate_projections=specs)) as circuit:
        del ctx
        if (circuit._cuda is None or circuit.ort.config_sha256 != upstream['ort_config_sha256']
                or circuit.tm2.config_sha256 != upstream['medulla_config_sha256']
                or circuit.t5.config_sha256 != t5['t5_config_sha256']
                or list(circuit.t5_edges) != t5['t5_edge_ids']
                or np.any(circuit.reference.cutover.matrix.data[edge_ids] != 0.)):
            raise RuntimeError('the candidate must replace three ordinary terms and preserve the input owners')
        ref = circuit.reference
        if ref.delay != upstream['declared_delay_ticks']:
            raise RuntimeError('candidate delay differs from the pinned native phase')
        delay = ref.delay
        pilot = circuit.make_pilot(monitor_bodies=bodies[len(MOTOR_BODIES):])
        prefix = observe(pilot, sequences['fixed_craft'], 0, onset)
        origin = pilot.checkpoint()
        probes = {}
        pending = {}
        repeat = False
        for held in (False, True):
            for name, frames in sequences.items():
                key = f'{name}_held' if held else name
                pilot.restore(origin)
                circuit.hold_candidate_release_at_rest('LPi_VS', held)
                if key == 'motion':
                    initial = observe(pilot, frames, onset, ACTIVE_REPEAT_EXPOSURE)
                    active = pilot.checkpoint()
                    after = observe(pilot, frames, ACTIVE_REPEAT_EXPOSURE, EXPOSURES)
                    pilot.restore(active)
                    again = observe(pilot, frames, ACTIVE_REPEAT_EXPOSURE, ACTIVE_REPEAT_EXPOSURE + 1)
                    pending = {now.name: int(np.count_nonzero(np.abs(now.route.history - start.route.history) > 1e-15))
                               for now, start in zip(active.circuit.candidates, origin.circuit.candidates, strict=True)}
                    repeat = all(same_bytes(after[field][:HOLD], values) for field, values in again.items())
                    probes[key] = joined((initial, after))
                else:
                    probes[key] = observe(pilot, frames, onset, EXPOSURES)
                print(f'Completed {key}', flush=True)
        route_digests = {name: owner.config_sha256 for name, owner in circuit._candidates.items()}
        args.output.mkdir(parents=True, exist_ok=False)
        trace_path = args.output / 'traces.npz'
        np.savez_compressed(trace_path, observed_bodies=bodies, physical_exposure_ticks=ticks,
                            **{f'{name}_{key}': values for name, trace in {'common': prefix, **probes}.items()
                               for key, values in trace.items()})
        oracle = {name: native_oracle(circuit, joined((prefix, trace)), bodies, name.endswith('_held'))
                  for name, trace in probes.items()}

    first_physical = int(ticks[onset])
    early = all(same_bytes(probes[name][key][:delay], probes[f'{name}_held'][key][:delay])
                for name in sequences for key in probes[name])
    comparison = {}
    for held in (False, True):
        selected = {name: probes[f'{name}_held' if held else name] for name in sequences}
        by_group, by_cell, muscle = compare(selected, first_physical, bodies, groups)
        comparison['held' if held else 'intact'] = {'groups': by_group, 'cells': by_cell, 'muscle': muscle}
    vs = bodies.index(T5D_TO_VS[1])
    q = {name: trace['point_voltage'][:, vs] for name, trace in probes.items()}
    intact = q['motion'] - q['fixed_craft']
    held = q['motion_held'] - q['fixed_craft_held']
    effects = {'intact': measure(intact, first_physical), 'held': measure(held, first_physical),
               'interaction': measure(intact - held, first_physical)}
    passed = early and repeat and all(check.get('first_mismatch') is None for check in oracle.values())
    with trace_path.open('rb') as stream:
        trace_sha = file_digest(stream, 'sha256').hexdigest()
    result = {'schema': 'mukha.binocular-native-graded.v1', **metadata, **replacements,
              'gpu': gpu, 'graph_sha256': GRAPH_ID, 'objects': 167216, 'pairs_in_graph': 25587572,
              'ordinary_contributions_removed': edge_ids, 'route_config_sha256': route_digests, 'delay_ticks': delay,
              'first_delay_bitwise_equal': early, 'active_checkpoint_replay_bitwise': repeat,
              'changed_history_entries_at_checkpoint': pending, 'oracle_tolerance_mv': ORACLE_TOLERANCE_MV,
              'oracle': oracle, 'comparisons': comparison, 'vs_effects': effects, 'engineering_pass': passed,
              'elapsed_seconds': perf_counter() - clock, 'traces_sha256': trace_sha}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'vs': effects, 'oracle': oracle, 'engineering_pass': passed}, allow_nan=False), flush=True)
    if not passed:
        raise RuntimeError('the native phase or restore contract failed; see the recorded observations')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'upstream', 't5', 'capture', 'frames', 'stock', 'cuda-toolkit-bin', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--preflight', action='store_true')
    run(cli.parse_args())
