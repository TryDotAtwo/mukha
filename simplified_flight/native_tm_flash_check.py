"""Compare native full-MaleCNS OFF responses with the archived Kohn Fig. 3A flash."""

import argparse
import json
from pathlib import Path

import numpy as np

from .flight_vision import FlightVision
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .tm_flash_evidence import summarize_trace
from .tm2_flash_check import frame
from .vs_native_off_population import DT_MS, FLOOR_MV, digest
from .vs_visual_population import Anatomy


PARENT_SHA = 'fc7694e1437519055c998ae76e461edf111f62d980b5cf746a0a9e6c14f46128'
OBSERVATION_SHA = 'b7c4dbbc934d6bb299a4d78d777e808c22d5ba164953a3aa607dc551073bb760'
DURATION_MS = 80
END_MS = 400
BLOCK_TICKS = 200
SOURCE_DT_MS = .2
TIME_MS = np.round(np.arange(round(END_MS / SOURCE_DT_MS)) * SOURCE_DT_MS, 9)


def trace_arm(pilot, initial_frame, recovery_frame):
    rows = []
    for tick in range(0, round(END_MS / DT_MS), BLOCK_TICKS):
        image = initial_frame if tick < round(DURATION_MS / DT_MS) else recovery_frame
        pilot.advance_held(tick, image, 25., BLOCK_TICKS, induction=False)
        rows.append(pilot.last_trace['point_voltage'][:, len(MOTOR_BODIES):])
    return np.concatenate(rows)


def summary(traces):
    """Rows are cell or recording; columns are times on the source observer grid."""
    if traces.ndim != 2 or traces.shape[1] != len(TIME_MS) or not np.isfinite(traces).all():
        raise ValueError('invalid flash voltage traces')
    delta = traces - traces[:, :1]
    early = TIME_MS < 100
    late = (TIME_MS >= 200) & (TIME_MS < 280)
    peaks = delta[:, early].max(axis=1)
    retained = peaks > FLOOR_MV
    early_times = TIME_MS[early][delta[:, early].argmax(axis=1)]
    late_means = delta[:, late].mean(axis=1)
    ratios = late_means[retained] / peaks[retained]
    mean_delta = delta.mean(axis=0)
    mean_shape = summarize_trace(mean_delta, TIME_MS, DURATION_MS)
    peak = mean_shape['early_peak_relative_to_onset_mv']
    mean_late = float(mean_delta[late].mean())
    return {'n': len(traces), 'positive_peak_count': int(retained.sum()),
            'early_peak_at_window_edge_count': int((retained & (early_times == TIME_MS[early][-1])).sum()),
            'median_positive_peak_time_ms': float(np.median(early_times[retained])) if retained.any() else None,
            'mean_trace': {**mean_shape, 'late_mean_mv': mean_late,
                           'late_to_peak': mean_late / peak if peak > FLOOR_MV else None},
            'late_positive_count': int((late_means > FLOOR_MV).sum()),
            'late_negative_count': int((late_means < -FLOOR_MV).sum()),
            'late_to_peak_range': [float(ratios.min()), float(ratios.max())] if len(ratios) else None}, mean_delta


def compare(dark, gray, families, source):
    # The native voltage trace is sampled at the end of its tick. Use the
    # pre-update zero at onset and 0.2, 0.4, ... 399.8 ms from the native trace.
    delta = dark - gray
    sampled = np.vstack((np.zeros_like(delta[0]), delta[1:-1:2]))
    native = {}
    means = {}
    for family in sorted(set(families)):
        native[family], means[family] = summary(sampled[:, families == family].T)
    comparison = {}
    for family in ('Tm1', 'Tm9'):
        recording, = source['measurements'][family]
        if recording['duration_ms'] != DURATION_MS:
            raise ValueError('the source condition is not 80 ms')
        metrics, mean = summary(np.asarray(recording['sweep_averaged_traces_mv'], dtype=np.float64))
        ratio = native[family]['mean_trace']['late_to_peak']
        low, high = metrics['late_to_peak_range']
        comparison[family] = {'recordings': metrics, 'mean_rmse_mv_descriptive':
                              float(np.sqrt(np.mean((means[family] - mean) ** 2))),
                              'native_mean_ratio_within_recorded_range': ratio is not None and low <= ratio <= high}
    return native, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'parent', 'observation', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    parent_path = args.parent / 'result.json'
    paths_file = args.parent / 'paths.json'
    if digest(parent_path) != PARENT_SHA or digest(args.observation) != OBSERVATION_SHA:
        raise ValueError('the population run or external observation differs')
    parent = json.loads(parent_path.read_bytes())
    if parent['graph_sha256'] != GRAPH_ID or digest(paths_file) != parent['paths_sha256']:
        raise ValueError('the native population path input differs')
    paths = json.loads(paths_file.read_bytes())
    source = json.loads(args.observation.read_bytes())
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    monitors = sorted({body for pre, post, _ in paths['lamina_to_tm'] for body in (pre, post)})
    families = np.array([anatomy.kind[body] for body in monitors])
    if set(families) != {'L2', 'L3', 'Tm1', 'Tm2', 'Tm4', 'Tm9'}:
        raise ValueError('the pinned path must expose each native stage')
    del anatomy

    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray, black = frame(0, .5), frame(0, 0.)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform 0.5 linear-RGB screen before flash')
    if vision.identity != parent['receptor_identity']:
        raise ValueError('the receptor map differs from the OFF population run')
    gray_drive, black_drive = (projector.project(eyes)[1] for eyes in (gray, black))
    if np.count_nonzero(gray_drive) or not np.all(black_drive < 0):
        raise RuntimeError('gray must be zero and the flash must darken all mapped receptors')
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector,
                                 cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
                                 additional_ort_projections=paths['retina_to_l3'],
                                 tm2_projections=paths['lamina_to_tm'], t5_projections=paths['tm_to_t5'])
    del ctx
    try:
        if circuit.reference.dt != DT_MS:
            raise RuntimeError('native time step differs from the flash protocol')
        meta = {'graph_sha256': GRAPH_ID, 'graph_objects': len(circuit.body_ids),
                'population_parent_sha256': PARENT_SHA, 'paths_sha256': parent['paths_sha256'],
                'source_observation_sha256': OBSERVATION_SHA, 'program_sha256': digest(Path(__file__)),
                'resident_sha256': digest(Path(__file__).with_name('resident_ort_pilot.py')),
                'projector': projector.metadata(), 'family_counts': {f: int((families == f).sum()) for f in sorted(set(families))},
                'nominal_weber': -1., 'on_ms': DURATION_MS, 'end_ms': END_MS, 'native_dt_ms': DT_MS,
                'comparison_dt_ms': SOURCE_DT_MS, 'induction': False}
        if args.preflight:
            print(json.dumps(meta, allow_nan=False))
            return

        import torch

        meta['gpu'] = torch.cuda.get_device_name()
        if circuit._cuda is None or 'RTX 3070' not in meta['gpu']:
            raise RuntimeError('the flash comparison requires the local RTX 3070')
        pilot = circuit.make_pilot(monitor_bodies=monitors)
        initial = pilot.checkpoint()
        gray_trace = trace_arm(pilot, gray, gray)
        print('Completed gray', flush=True)
        pilot.restore(initial)
        dark_trace = trace_arm(pilot, black, frame(round(DURATION_MS / DT_MS), .5))
        print('Completed flash', flush=True)
        native, source_comparison = compare(dark_trace, gray_trace, families, source)
        tm = np.char.startswith(families, 'Tm')
        first = np.flatnonzero(np.any(np.abs(dark_trace[:, tm] - gray_trace[:, tm]) > FLOOR_MV, axis=1))
        cutoff = 2 * circuit.reference.delay + 1
        max_gray_drift = float(np.abs(gray_trace - gray_trace[0]).max())
        gate = bool(len(first) and first[0] >= cutoff and max_gray_drift <= FLOOR_MV)
        late = [native[f]['mean_trace']['late_mean_mv'] for f in ('Tm1', 'Tm9')]
        output = {'schema': 'mukha.native-tm-flash-check.v1', **meta, 'engineering_pass': gate,
                  'first_tm_difference_tick_zero_based': int(first[0]) if len(first) else None,
                  'minimum_two_hop_tick_zero_based': cutoff, 'gray_max_drift_mv': max_gray_drift,
                  'native': native, 'source_comparison': source_comparison,
                  'reproduces_tm1_negative_tm9_positive_late_phase': late[0] < -FLOOR_MV and late[1] > FLOOR_MV,
                  'physiology_scope': 'somatic timing and normalized shape, RGB-to-retinal drive uncalibrated; no fit'}
        args.output.mkdir(exist_ok=False)
        trace_path = args.output / 'traces.npz'
        np.savez_compressed(trace_path, bodies=np.array(monitors, dtype=np.int64), families=families,
                            gray=gray_trace, flash=dark_trace)
        output['traces_sha256'] = digest(trace_path)
        (args.output / 'result.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(json.dumps(output, allow_nan=False), flush=True)
        if not gate:
            raise RuntimeError('inspect the saved flash control result')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
