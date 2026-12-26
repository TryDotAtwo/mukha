"""Fast dispatch/restore fixture and a bounded resident CPU comparison.

Use --fixture with a built native Hines library. Supply the original locked
graph inputs and tick-32 checkpoint for the optional full-graph comparison.
"""
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from types import ModuleType
from unittest.mock import patch

import numpy as np

from . import resident_pitch_check as pitch


PARENT_SHA = 'c123e0303f6285df9f10d70b61ce530d4dfcccd6a5566a418c56416438676b95'
START, SPLIT, END = 32, 37, 43
ACTIVE_TICK = 42
ACTIVE_EDGES = (804997, 1343209)
PARENT_DRIVEN_BODIES = (11327, 11402, 11734, 11900, 12569, 14292, 19083, 42582, 58662, 522760)


def checkpoint_codec():
    # The archived worker's Linux-only RSS counter is unused by its codec.
    from importlib import import_module

    module = 'apl_combined_full_cpu_worker_20261122'
    if sys.platform == 'win32':
        with patch.dict(sys.modules, {'resource': ModuleType('resource')}):
            return import_module(module)
    return import_module(module)


def exact(left, right, label):
    if left.keys() != right.keys():
        raise AssertionError(f'{label}: fields differ')
    for name, expected in left.items():
        actual = right[name]
        if (expected.shape != actual.shape or expected.dtype != actual.dtype or
                expected.tobytes() != actual.tobytes()):
            raise AssertionError(f'{label}: field {name} differs')


def check_fixture(library):
    from apl_combined_cpu_native_hines_20261130 import NativeHinesCPUReference
    from test_apl_full_graph_timed import drive, fixture

    flat = checkpoint_codec().flat
    _, params, (row, col, counts, weights, boundary) = fixture()
    edge = next(int(j) for j in range(row[3], row[4]) if col[j] == 0)
    counts[edge], weights[edge] = 2, .04
    ctx = dict(ids=np.arange(4), row=row, col=col, counts=counts, weight=weights,
               sensory=np.array([1, 0, 0, 0], dtype=np.uint8),
               pairs=dict(edge_ids=np.array([edge]), selected_contacts=np.array([1]),
                          teacher=np.array([0]), group_ids=np.array([0])))
    argv = ['resident_pitch_check', '--backend', 'cpu', '--apl-native-library', str(library), *(
        val for field in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'body', 'asset-manifest',
                          'receptor-table', 'output') for val in ('--' + field, 'fixture'))]

    def run(args):
        with patch('male_cns_artificial_profile_20261122.load_boundary', return_value=(boundary, params)):
            python = pitch.CpuCircuit(ctx, args.boundary_dir)
            native = pitch.CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
            if (isinstance(python.reference, NativeHinesCPUReference)
                    or not isinstance(native.reference, NativeHinesCPUReference)):
                raise AssertionError('Incorrect CLI solver selection')
            apl = python.reference.apl
            for tick in range(12):
                if tick == 6:
                    saved = python.checkpoint()
                    pending(saved, python.reference.delay)
                    native = pitch.CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
                    native.restore(saved)
                point, _ = drive(tick)
                if tick < 6:
                    point[0] = 2.
                kwargs = dict(induction=1, observe_nodes=[0, 3])
                exact(python.advance(tick, point[None, :], **kwargs),
                      native.advance(tick, point[None, :], **kwargs), f'fixture tick {tick}')
                exact(flat(python.checkpoint(), apl), flat(native.checkpoint(), apl), f'fixture state {tick}')
        return {'visual_bridge_discriminates': True}

    with patch.object(sys, 'argv', argv), patch.object(pitch, 'run', side_effect=run):
        if pitch.main() != 0:
            raise AssertionError('Fixture failed through the normal CLI')


def pending(state, delay):
    point = state['point']
    slots = [(point['tick'] + k + 1) % (delay + 1) for k in range(delay)]
    counts = {'point': int(np.count_nonzero(point['point_ring'][slots])),
              'apl': {i: int(np.count_nonzero(values[slots])) for i, values in point['local_ring'].items()},
              'release': int(np.count_nonzero(state['release_ring'][slots]))}
    if min(counts['point'], counts['release'], *counts['apl'].values()) <= 0:
        raise AssertionError(f'Expected each delayed event path to be occupied: {counts}')
    return counts


def compare_full(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, MAPPING_SHA, file_sha, load_graph, require_sha

    codec = checkpoint_codec()
    require_sha(args.snapshot, PARENT_SHA, 'archived induction-1 CPU snapshot')
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    child_ids = (10704, 11402, 11327, 11900, 12569, 58662, 42582, *pitch.MOTOR_BODIES)
    nodes = np.array([int(np.flatnonzero(ctx['ids'] == body)[0]) for body in child_ids])
    drive = np.zeros((1, len(ctx['ids'])))

    def run(library, saved, start, cache_at_split=False, rebuild=False):
        clock = time.perf_counter()
        circuit = pitch.CpuCircuit(ctx, args.boundary_dir, apl_native_library=library)
        model = circuit.reference
        apl = model.apl
        if rebuild:
            # Same archived induction-1 input schedule. No imported fields or
            # changed digests when the platform cannot restore the old parent.
            source = np.searchsorted(ctx['ids'], PARENT_DRIVEN_BODIES)
            if tuple(ctx['ids'][source]) != PARENT_DRIVEN_BODIES:
                raise AssertionError('Archived pulse identities differ')
            pulse = drive.copy()
            pulse[0, source] = 68.75
            for tick in range(start):
                circuit.advance(tick, pulse if tick in (0, 23) else drive, induction=1, observe_nodes=nodes)
            saved = codec.flat(circuit.checkpoint(), apl)
        else:
            circuit.restore(codec.unflat(saved, apl))
        if circuit.tick != start:
            raise AssertionError('Wrong restored start tick')
        checkpoint = circuit.checkpoint()
        exact(saved, codec.flat(checkpoint, apl), f'initial tick {start}')
        setup = time.perf_counter() - clock
        start_pending = pending(checkpoint, model.delay)
        records, timing, split, active = [], [], None, None
        pair_indices = np.searchsorted(model.local_edge_ids, ACTIVE_EDGES)
        if tuple(model.local_edge_ids[pair_indices]) != ACTIVE_EDGES:
            raise AssertionError('Wrong partial pair identities')
        for tick in range(start, END):
            if tick == ACTIVE_TICK:
                old = (tick + 1) % (model.delay + 1)
                active = model.release_ring[old, pair_indices].copy()
                if np.any(active <= 0) or np.any(model.local_selected[pair_indices] >= model.local_total[pair_indices]):
                    raise AssertionError('Archived active partial release was not exercised')
            tick_start = time.perf_counter_ns()
            trace = circuit.advance(tick, drive, induction=1, observe_nodes=nodes)
            timing.append((time.perf_counter_ns() - tick_start) / 1e6)
            records.append(trace)
            if cache_at_split and circuit.tick == SPLIT:
                state = circuit.checkpoint()
                pending(state, model.delay)
                split = codec.flat(state, apl)
        terminal = codec.flat(circuit.checkpoint(), apl)
        circuit.close()
        return records, terminal, split, active, timing, setup, start_pending, saved

    archived = codec.load_npz(args.snapshot)
    python = run(None, archived, START, True, rebuild=args.rebuild_local_parent)
    gc.collect()
    native = run(args.library, python[7], START, True)
    gc.collect()
    exact(python[2], native[2], f'split {SPLIT}')
    # Use fresh buffers and the actual serialized checkpoint representation.
    with io.BytesIO() as stream:
        np.savez(stream, **native[2])
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            split = {key: arrays[key] for key in arrays.files}
    resumed = run(args.library, split, SPLIT)
    for label, first, alternative in (('native', START, native), ('restored', SPLIT, resumed)):
        for tick, trace in enumerate(alternative[0], start=first):
            exact(python[0][tick - START], trace, f'{label} tick {tick}')
        exact(python[1], alternative[1], f'{label} terminal {END}')
        exact({'release': python[3]}, {'release': alternative[3]}, f'{label} active pair release')

    return {'passed': True, 'scope': 'resident_cpu_fixed_current_apl_on_active_window',
            'platform': platform.platform(), 'python': platform.python_version(), 'numpy': np.__version__,
            'graph_sha256': GRAPH_ID, 'boundary_sha256': MAPPING_SHA, 'archived_snapshot_sha256': PARENT_SHA,
            'parent': {'rebuilt_locally': args.rebuild_local_parent,
                       'pulse_ticks': [0, 23], 'pulse_mv': 68.75, 'pulse_body_ids': PARENT_DRIVEN_BODIES,
                       'state_sha256': codec.state_sha(python[7]),
                       'archived_configuration_sha256': archived['config_digest'].item(),
                       'configuration_sha256': python[7]['config_digest'].item()},
            'library_sha256': file_sha(args.library), 'start': START, 'split': SPLIT, 'end': END,
            'induction': 1, 'per_tick_readout_bitwise': True, 'terminal_checkpoint_bitwise': True,
            'checkpoint_fields': sorted(python[1]), 'terminal_state_sha256': codec.state_sha(python[1]),
            'native_split_sha256': codec.state_sha(split), 'monitor_body_ids': child_ids,
            'pending': {'start': python[6], 'split': resumed[6]},
            'partial_release_on_tick': ACTIVE_TICK, 'active_edge_ids': ACTIVE_EDGES,
            'active_edge_release': python[3].tolist(),
            'timing': {name: {'wall_ms_per_tick': row[4],
                              'median_wall_ms_per_tick': statistics.median(row[4]), 'setup_s': row[5]}
                       for name, row in (('python', python), ('native', native), ('native_restored', resumed))},
            'source_sha256': {module: hashlib.sha256(Path(sys.modules[module].__file__).read_bytes()).hexdigest()
                              for module in ('__main__', 'simplified_flight.resident_pitch_check',
                                             'apl_combined_cpu_reference_20261122',
                                             'apl_combined_cpu_native_hines_20261130',
                                             'apl_hines_native_benchmark_20261130')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--rebuild-local-parent', action='store_true',
                        help='recreate the archived input schedule on this host before the measured window')
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'snapshot', 'output'):
        parser.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    if args.fixture:
        check_fixture(args.library)
        print('PASS resident CLI dispatch and active tiny checkpoint/restore', flush=True)
        return 0
    if not all((args.graph_dir, args.pairs, args.library_dir, args.boundary_dir, args.snapshot, args.output)):
        parser.error('full graph requires all six input/output paths')
    result = compare_full(args)
    report = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    args.output.write_text(report, encoding='utf-8')
    print(report, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
