"""Read left Tm4/Tm9 in the full CUDA model under a retinal square grating."""

import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import time

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .resident_lamina_ort_check import CONTRAST_GAIN, EDGE_SHA
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_native_off_population import DT_MS, digest
from .vs_visual_population import Anatomy


LAMINA = {'Tm4': 'L2', 'Tm9': 'L3'}
SHAPE = (96, 192, 3)
CADENCE_HZ = 180
CYCLE_MS = 2000
FRAMES_PER_CYCLE = 360
CYCLE_TICKS = round(CYCLE_MS / DT_MS)
WIDTH, HEIGHT = 32., 40.  # angular half spans of the engineering screen
FLOOR_MV = 1e-8


def left_paths(anatomy, l2_file):
    if digest(l2_file) != EDGE_SHA['l2']:
        raise ValueError('unexpected direct R1–R6→L2 file')
    records = csv.DictReader(StringIO(l2_file.read_text(encoding='utf8')))
    eligible = {body: column for body, column in anatomy.receptors.items() if column[0] == 'L'}
    mapped_l2 = {(int(row['r16_body_id']), int(row['l2_body_id'])) for row in records}
    retinal_l3, outputs, anchors = set(), set(), {}
    for tm, family in anatomy.kind.items():
        if family not in LAMINA or anatomy.side[tm] != 'L':
            continue
        expected = anatomy.typed(anatomy.inputs(tm), LAMINA[family])
        mapped, focal = 0, Counter()
        for body, _, count in expected:
            if anatomy.side[body] != 'L':
                continue
            feeds = [(pre, n) for pre, _, n in anatomy.inputs(body) if pre in eligible and
                     (family == 'Tm9' or (pre, body) in mapped_l2)]
            if not feeds:
                continue
            mapped += count
            outputs.add((body, tm, count))
            if family == 'Tm9':
                retinal_l3.update((pre, body, n) for pre, n in feeds)
            norm = sum(n for _, n in feeds)
            for pre, n in feeds:
                focal[eligible[pre]] += count * (n / norm)
        total = sum(n for _, _, n in expected)
        if focal and mapped >= total / 2:
            column = min(focal, key=lambda col: (-focal[col], col))
            anchors[tm] = {'family': family, 'column': column, 'covered_primary_contacts': mapped,
                           'all_primary_contacts': total}
    shared = set.intersection(*({row['column'] for row in anchors.values() if row['family'] == family}
                                for family in LAMINA))
    if not shared:
        raise ValueError('no common left-eye focal columns under the registered coverage rule')
    matched = {body: row for body, row in sorted(anchors.items()) if row['column'] in shared}
    feeds = {body for body, target, _ in outputs if target in matched}
    layout = {body: anatomy.kind[body] for body in sorted(feeds | matched.keys())}
    return sorted(retinal_l3), sorted(outputs), matched, layout


def screen_frames(projector, vision, period_deg, direction):
    # Render a warped screen in the eye's angular coordinates before sampling receptors.
    height, width, _ = SHAPE
    lon = (np.arange(width) + .5) * (360. / width) - 180.
    lat = 90. - (np.arange(height) + .5) * (180. / height)
    face = (np.abs(lon[None, :] - 20.) < WIDTH) & (np.abs(lat[:, None]) < HEIGHT)
    gray = np.full(SHAPE, .5, dtype=np.float32)
    gray.setflags(write=False)
    frames = []
    for index in range(FRAMES_PER_CYCLE):
        phase = 2. * np.pi * (lat[:, None] / period_deg - direction * index / FRAMES_PER_CYCLE)
        pixels = gray.copy()
        pixels[face] = np.broadcast_to(np.sin(phase) >= 0., face.shape)[face][:, None]
        pixels.setflags(write=False)
        frames.append(EyeFrame(0, pixels, gray))
    ticks = np.rint(np.arange(len(frames) + 1) * (1000. / CADENCE_HZ / DT_MS)).astype(np.int64)
    if ticks[-1] != CYCLE_TICKS or not (np.diff(ticks) > 0).all():
        raise RuntimeError('invalid projector clock')
    drive = np.stack([projector.project(frame)[1] for frame in frames])
    if np.any(drive[:, vision._right]) or np.any(np.ptp(drive[:, vision._left], axis=0) <= FLOOR_MV):
        raise RuntimeError('projector must illuminate each mapped left ray and leave the right eye at baseline')
    input_f1 = 2. * np.abs(np.fft.rfft(drive, axis=0)[1]) / FRAMES_PER_CYCLE
    return frames, ticks, input_f1[vision._left]


def analyze(values, tracks, layout, matched, source, period):
    if values.shape != (CYCLE_TICKS, len(layout)) or not np.isfinite(values).all():
        raise RuntimeError('invalid full-cycle native voltage')
    amplitudes = 2. * np.abs(np.fft.rfft(values, axis=0)[1]) / CYCLE_TICKS
    by_body = dict(zip(layout, amplitudes.tolist(), strict=True))
    group = {}
    for family in LAMINA:
        by_column = {}
        for body, row in matched.items():
            if row['family'] == family:
                by_column.setdefault(row['column'], []).append(by_body[body])
        column_f1 = [float(np.median(samples)) for samples in by_column.values()]
        group[family] = {'bodies': sum(map(len, by_column.values())), 'columns': len(column_f1),
                         'median': float(np.median(column_f1)),
                         'q10_q90': np.quantile(column_f1, [.1, .9]).tolist()}
    source_index = source['spatial_period_deg'].index(period)
    lower_ratio = (min(source['cohorts']['Tm4']['f1_mv_by_period'][source_index]) /
                   max(source['cohorts']['Tm9']['f1_mv_by_period'][source_index]))
    medians = [record['median'] for record in group.values()]
    observable = min(medians) > FLOOR_MV
    summary = {'group_f1_mv': group, 'both_tm_groups_observable': observable,
               'tm4_over_tm9_column_median_f1_ratio': medians[0] / medians[1] if observable else None,
               'source_smallest_observed_ratio': lower_ratio, 'f1_by_body_mv': by_body}
    if tracks:
        prev = tracks[-1]['group_f1_mv']
        summary['regime_change_relative_by_type'] = {
            family: abs(row['median'] / prev[family]['median'] - 1.)
            if prev[family]['median'] > FLOOR_MV else None for family, row in group.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'source', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--period-deg', type=int, default=25, choices=(25, 50))
    parser.add_argument('--direction', type=int, default=1, choices=(-1, 1))
    parser.add_argument('--expected-gpu', default='NVIDIA GeForce RTX 3060')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    gpu = None
    if not args.preflight:
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError('the grating run requires one visible CUDA device')
        gpu = torch.cuda.get_device_name()
        if gpu.casefold() != args.expected_gpu.casefold():
            raise RuntimeError(f'expected {args.expected_gpu!r}, found {gpu!r}')

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    source = json.loads(args.source.read_bytes())
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    graph_objects = len(anatomy.ids)
    first, relay, matched, layout = left_paths(anatomy, args.l2_edges)
    anatomy.inputs.cache_clear()
    del anatomy
    gray = np.full(SHAPE, .5, dtype=np.float32)
    baseline = EyeFrame(0, gray, gray)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    projector = AdaptedFlightVision(vision, baseline, baseline_scope='left-eye screen; uniform RGB 0.5 rest',
                                    contrast_gain=CONTRAST_GAIN)
    frames, ticks, sensory_f1 = screen_frames(projector, vision, args.period_deg, args.direction)
    metadata = {'schema': 'mukha.native-left-tm-square-grating.v1', 'graph_sha256': GRAPH_ID,
                'graph_objects': graph_objects, 'gpu': gpu,
                'program_sha256': digest(Path(__file__)), 'source_sha256': digest(args.source),
                'dt_ms': DT_MS, 'induction': False, 'stimulus_side': 'L', 'wavelength_deg': args.period_deg,
                'elevation_direction': args.direction, 'cadence_hz': CADENCE_HZ, 'frequency_hz': .5,
                'scope': 'square angular screen, provisional optics and uncalibrated irradiance; no parameter fit',
                'projector': projector.metadata(), 'retinal_f1_quantiles_mv_per_tick':
                np.quantile(sensory_f1, [0., .5, 1.]).tolist(),
                'paths': {'retina_to_L3': len(first), 'lamina_to_Tm': len(relay), 'monitored': len(layout)},
                'matched_focal_columns': len({row['column'] for row in matched.values()})}
    print(json.dumps(metadata, allow_nan=False), flush=True)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, additional_ort_projections=first, tm2_projections=relay,
                                 cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)
    del ctx
    try:
        if circuit.reference.dt != DT_MS:
            raise RuntimeError('unexpected native timestep')
        pilot = circuit.make_pilot(monitor_bodies=tuple(layout))
        initial = pilot.checkpoint()
        pilot.advance_held(0, baseline, 25., 2, induction=False)
        if np.any(pilot.last_trace['spikes']) or np.ptp(pilot.last_trace['point_voltage'], axis=0).max() > FLOOR_MV:
            raise RuntimeError('gray checkpoint is not stationary')
        pilot.restore(initial)
        if args.preflight:
            pilot.advance_held(0, frames[0], 25., 2, induction=False)
            print('preflight passed', flush=True)
            return

        if circuit._cuda is None:
            raise RuntimeError('expected the resident CUDA circuit')
        args.output.mkdir()
        (args.output / 'input.json').write_text(json.dumps({**metadata, 'retina_to_L3': first,
            'lamina_to_Tm': relay, 'monitors': layout, 'matched': matched, 'frame_start_ticks': ticks.tolist()},
            indent=2, allow_nan=False) + '\n', encoding='utf8')
        histories = []
        started = time.monotonic()
        for cycle in range(3):
            values = np.empty((CYCLE_TICKS, len(layout)), dtype=np.float64)
            spikes = np.zeros(len(layout), dtype=np.int64)
            for frame, lo, hi in zip(frames, ticks[:-1], ticks[1:], strict=True):
                pilot.advance_held(cycle * CYCLE_TICKS + int(lo), frame, 25., int(hi - lo), induction=False)
                values[lo:hi] = pilot.last_trace['point_voltage'][:, len(MOTOR_BODIES):]
                spikes += pilot.last_trace['spikes'][:, len(MOTOR_BODIES):].sum(axis=0, dtype=np.int64)
            summary = analyze(values, histories, layout, matched, source, args.period_deg)
            summary['spikes_by_body'] = dict(zip(layout, spikes.tolist(), strict=True))
            summary['elapsed_wall_s'] = time.monotonic() - started
            histories.append(summary)
            (args.output / f'cycle_{cycle + 1}.json').write_text(json.dumps(summary, indent=2, allow_nan=False) +
                                                                 '\n', encoding='utf8')
            print(cycle + 1, summary['group_f1_mv'], summary['elapsed_wall_s'], flush=True)
        archive = args.output / 'final_cycle.npz'
        np.savez_compressed(archive, body_ids=np.array(tuple(layout)), voltage=values)
        last = histories[-1]
        stable = all(change is not None and change < .05
                     for change in last['regime_change_relative_by_type'].values())
        ratio = last['tm4_over_tm9_column_median_f1_ratio']
        result = {**metadata, 'stable_last_two_cycles': stable, 'last_cycle': last,
                  'observed_amplitude_rank_matches': stable and ratio is not None and ratio > 1.,
                  'observed_minimum_spacing_matches': stable and ratio is not None and
                      ratio >= last['source_smallest_observed_ratio'],
                  'final_cycle_sha256': digest(archive), 'physiology_accepted': False}
        (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
