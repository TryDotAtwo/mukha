"""Profile normal resident CPU ticks against the established local active parent."""
import argparse
import cProfile
import gc
import io
import json
from pathlib import Path
import pstats
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import resident_pitch_check as pitch
from .test_resident_native_hines import (
    ACTIVE_EDGES, ACTIVE_TICK, END, PARENT_DRIVEN_BODIES, SPLIT, START, checkpoint_codec, exact, pending,
)


def exact_body_indices(ids, bodies):
    indices = np.searchsorted(ids, bodies)
    if tuple(ids[indices]) != bodies:
        raise ValueError('Pinned observation body identities differ')
    return indices


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf8')


class ActiveWindow:
    def __init__(self, args):
        from male_cns_artificial_profile_20261122 import GRAPH_ID, file_sha, load_graph

        self.args = args
        self.previous = json.loads(args.accepted.read_bytes())
        if (self.previous['passed'] is not True or self.previous['graph_sha256'] != GRAPH_ID or
                self.previous['library_sha256'] != file_sha(args.library) or
                (self.previous['start'], self.previous['end']) != (START, END)):
            raise ValueError('Expected accepted native Hines receipt and library')
        self.ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        self.codec = checkpoint_codec()
        self.drive = np.zeros((1, len(self.ctx['ids'])))
        bodies = tuple(self.previous['monitor_body_ids'])
        self.observe = exact_body_indices(self.ctx['ids'], bodies)

    def circuit(self, sparse=False):
        return pitch.CpuCircuit(self.ctx, self.args.boundary_dir, apl_native_library=self.args.library,
                                sparse_point_route=sparse)

    def step(self, circuit, tick, drive=None):
        return circuit.advance(tick, self.drive if drive is None else drive, induction=1,
                               observe_nodes=self.observe)

    def restore(self, circuit, arrays, start):
        circuit.restore(self.codec.unflat(arrays, circuit.reference.apl))
        if circuit.tick != start:
            raise ValueError('Restored window starts at the wrong tick')

    def build_parent(self, circuit):
        pulse = self.drive.copy()
        pulse[0, exact_body_indices(self.ctx['ids'], PARENT_DRIVEN_BODIES)] = 68.75
        for tick in range(START):
            self.step(circuit, tick, pulse if tick in (0, 23) else self.drive)
        state = circuit.checkpoint()
        pending(state, circuit.reference.delay)
        arrays = self.codec.flat(state, circuit.reference.apl)
        if self.codec.state_sha(arrays) != self.previous['parent']['state_sha256']:
            raise ValueError('Compatible local parent bytes differ from the accepted test')
        return arrays

    def load_parent(self):
        parent = self.codec.load_npz(self.args.parent)
        if self.codec.state_sha(parent) != self.previous['parent']['state_sha256']:
            raise ValueError('Saved local parent bytes differ from the accepted test')
        return parent


def profile(args, window):
    circuit = window.circuit()
    parent = window.build_parent(circuit)
    args.parent.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.parent, **parent)
    previous = window.previous
    profiler = cProfile.Profile()
    elapsed = []
    arrivals = []
    for tick in range(START, END):
        model = circuit.reference
        slot = (tick + 1) % (model.delay + 1)
        arrivals.append(int(np.count_nonzero(model.point_ring[slot])))
        before = time.perf_counter_ns()
        profiler.enable()
        window.step(circuit, tick)
        profiler.disable()
        elapsed.append((time.perf_counter_ns() - before) / 1e6)
    terminal = window.codec.state_sha(window.codec.flat(circuit.checkpoint(), circuit.reference.apl))
    if terminal != previous['terminal_state_sha256'] or arrivals[ACTIVE_TICK - START] <= 0:
        raise ValueError('Profile did not exercise the accepted window')
    cstats = pstats.Stats(profiler)
    count = END - START
    rows = sorted(cstats.stats.items(), key=lambda item: item[1][3], reverse=True)
    relevant = [(key, values) for key, values in rows if values[3] >= .001 * count]
    profile_rows = [{'file': Path(file).name, 'line': line, 'name': name, 'calls': ncalls,
                     'self_ms_per_tick_mean': 1000 * own / count,
                     'inclusive_ms_per_tick_mean': 1000 * total / count}
                    for (file, line, name), (_, ncalls, own, total, _) in relevant]
    return {'passed': True, 'scope': 'cprofile_resident_native_hines_same_active_window',
            'inclusive_times_overlap': True, 'start': START, 'end': END,
            'ordinary_spike_arrivals_by_tick': arrivals, 'median_profiled_ms_per_tick': statistics.median(elapsed),
            'wall_profiled_ms_per_tick': elapsed, 'profile': profile_rows,
            'parent_state_sha256': previous['parent']['state_sha256'], 'terminal_state_sha256': terminal}


def fixture(library):
    from scipy.sparse import csr_matrix
    from apl_combined_cpu_sparse_point_20261130 import BinaryPointRoute
    from test_apl_full_graph_timed import drive, fixture as original

    matrix = csr_matrix(([1e16, -1e16, 1.0], ([0, 0, 0], [0, 1, 2])), shape=(65, 65))
    boundary = SimpleNamespace(node_count=65, route=lambda *_: (np.full(65, -0.), {}))
    reference = lambda activity, _: (boundary.route()[0] + matrix @ activity, {})
    route = BinaryPointRoute(SimpleNamespace(matrix=matrix, boundary=boundary,
                                            edge_weights=None, route=reference))
    for activity in (np.full(65, -0.), np.r_[np.ones(3), np.zeros(62)],
                     np.r_[.75, np.ones(2), np.zeros(62)], np.ones(65)):
        expected, _ = reference(activity, {})
        actual, _ = route(activity, {})
        exact({'route': expected}, {'route': actual}, 'signed zero, order and fallback fixture')
    if route.path_counts != {'empty': 1, 'sparse': 1, 'dense': 2}:
        raise AssertionError('Ordered readout fixture failed to exercise all paths')
    boundary.route = lambda *_: (np.zeros(65, dtype=np.int64), {})
    for activity in (np.zeros(65), np.r_[np.ones(3), np.zeros(62)]):
        expected, _ = reference(activity, {})
        actual, _ = route(activity, {})
        exact({'route': expected}, {'route': actual}, 'empty point contact boundary fixture')

    _, params, (row, col, counts, weights, graph_boundary) = original()
    edge = next(int(i) for i in range(row[3], row[4]) if col[i] == 0)
    counts[edge], weights[edge] = 2, .04
    ctx = dict(ids=np.arange(4), row=row, col=col, counts=counts, weight=weights,
               sensory=np.array([1, 0, 0, 0], dtype=np.uint8),
               pairs=dict(edge_ids=np.array([edge]), selected_contacts=np.array([1]),
                          teacher=np.array([0]), group_ids=np.array([0])))
    argv = ['resident_pitch_check', '--backend', 'cpu', '--apl-native-library', str(library),
            '--sparse-point-route', *(value for field in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir',
                                                         'body', 'asset-manifest', 'receptor-table', 'output')
                                      for value in ('--' + field, 'fixture'))]
    codec = checkpoint_codec()

    def run(args):
        def make(fast):
            return pitch.CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library,
                                    sparse_point_route=fast)

        with patch('male_cns_artificial_profile_20261122.load_boundary', return_value=(graph_boundary, params)):
            baseline, candidate = make(False), make(args.sparse_point_route)
            if not hasattr(candidate.reference, 'point_route'):
                raise AssertionError('CLI ignored the routing option')
            apl = baseline.reference.apl
            for tick in range(12):
                if tick == 6:
                    state = candidate.checkpoint()
                    pending(state, candidate.reference.delay)
                    candidate = make(True)
                    candidate.restore(state)
                stimulus, _ = drive(tick)
                if tick < 6:
                    stimulus[0] = 2.
                kwargs = dict(induction=1, observe_nodes=[0, 3])
                exact(baseline.advance(tick, stimulus[None, :], **kwargs),
                      candidate.advance(tick, stimulus[None, :], **kwargs), f'local fixture tick {tick}')
                exact(codec.flat(baseline.checkpoint(), apl),
                      codec.flat(candidate.checkpoint(), apl), f'local fixture state {tick}')
        return {'visual_bridge_discriminates': True}

    with patch.object(sys, 'argv', argv), patch.object(pitch, 'run', side_effect=run):
        if pitch.main() != 0:
            raise AssertionError('Resident CLI fixture failed')


def compare(window):
    codec = window.codec
    parent = window.load_parent()
    begin = time.perf_counter()
    baseline = window.circuit()
    baseline_setup_s = time.perf_counter() - begin
    begin = time.perf_counter()
    candidate = window.circuit(sparse=True)
    sparse_setup_s = time.perf_counter() - begin
    for circuit in (baseline, candidate):
        window.restore(circuit, parent, START)
    apl = baseline.reference.apl
    start_pending = pending(baseline.checkpoint(), baseline.reference.delay)

    def saved(circuit):
        return codec.flat(circuit.checkpoint(), apl)

    def timed(circuit, tick, samples):
        start = time.perf_counter_ns()
        value = window.step(circuit, tick)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        return value

    def local_release(circuit):
        owner = circuit.reference
        rows = np.searchsorted(owner.local_edge_ids, ACTIVE_EDGES)
        if tuple(owner.local_edge_ids[rows]) != ACTIVE_EDGES:
            raise AssertionError('Active partial edge identity differs')
        slot = (owner.tick + 1) % (owner.delay + 1)
        values = owner.release_ring[slot, rows].copy()
        if np.any(values <= 0.0) or np.any(owner.local_selected[rows] >= owner.local_total[rows]):
            raise AssertionError('Active partial release missing')
        return {'release': values}

    regular_ms, sparse_ms, traces = [], [], {}
    for tick in range(START, END):
        if tick == ACTIVE_TICK:
            release = local_release(baseline)
            exact(release, local_release(candidate), 'active release')
        if tick % 2:
            sparse = timed(candidate, tick, sparse_ms)
            dense = timed(baseline, tick, regular_ms)
        else:
            dense = timed(baseline, tick, regular_ms)
            sparse = timed(candidate, tick, sparse_ms)
        exact(dense, sparse, f'ordinary selected observations tick {tick}')
        traces[tick] = dense
        if candidate.tick == SPLIT:
            state = candidate.checkpoint()
            split_pending = pending(state, candidate.reference.delay)
            exact(saved(baseline), codec.flat(state, apl), 'split checkpoint')
    expected = saved(baseline)
    exact(expected, saved(candidate), 'terminal checkpoint')
    terminal_digest = codec.state_sha(expected)
    if terminal_digest != window.previous['terminal_state_sha256']:
        raise AssertionError('Terminal bytes differ from the earlier accepted run')
    counts = candidate.reference.point_route.path_counts.copy()
    index_bytes = candidate.reference.point_route.index_bytes
    if counts != {'empty': 10, 'sparse': 1, 'dense': 0}:
        raise AssertionError(f'The real window did not discriminate sparse and empty modes: {counts}')

    del baseline, candidate, circuit
    gc.collect()
    with io.BytesIO() as stream:
        np.savez(stream, **codec.flat(state, apl))
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            split = {key: arrays[key] for key in arrays.files}
    resumed = window.circuit(sparse=True)
    window.restore(resumed, split, SPLIT)
    resumed_ms = []
    for tick in range(SPLIT, END):
        if tick == ACTIVE_TICK:
            exact(release, local_release(resumed), 'restored active release')
        actual = timed(resumed, tick, resumed_ms)
        exact(traces[tick], actual, f'restored observations tick {tick}')
    exact(expected, saved(resumed), 'restored terminal checkpoint')

    timing = {label: {'wall_ms_per_tick': samples, 'median_ms_per_tick': statistics.median(samples)}
              for label, samples in (('baseline_native_hines', regular_ms), ('sparse_point', sparse_ms),
                                     ('sparse_restored', resumed_ms))}
    return {'passed': True, 'scope': 'exact_sparse_point_route_on_resident_cpu', 'start': START, 'end': END,
            'split': SPLIT, 'checkpoint_fields': sorted(expected), 'bitwise_native': True, 'bitwise_restore': True,
            'graph_sha256': window.previous['graph_sha256'], 'parent_state_sha256': codec.state_sha(parent),
            'terminal_state_sha256': terminal_digest, 'pending': {'start': start_pending, 'split': split_pending},
            'paths': counts, 'extra_csc_bytes': index_bytes, 'active_release': release['release'].tolist(),
            'active_edge_ids': ACTIVE_EDGES, 'active_tick': ACTIVE_TICK, 'timing': timing,
            'setup_seconds': {'baseline': baseline_setup_s, 'sparse': sparse_setup_s},
            'same_input_timing_order_alternates': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--compare', action='store_true')
    modes.add_argument('--fixture', action='store_true')
    parser.add_argument('--library', type=Path, required=True)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'accepted', 'parent', 'output'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.fixture:
        fixture(args.library)
        print('PASS resident sparse routing CLI, ordered sums, active queues and restore', flush=True)
        return 0
    if not all((args.graph_dir, args.pairs, args.library_dir, args.boundary_dir, args.accepted, args.parent, args.output)):
        parser.error('real active window requires all pinned asset paths')
    window = ActiveWindow(args)
    result = compare(window) if args.compare else profile(args, window)
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
