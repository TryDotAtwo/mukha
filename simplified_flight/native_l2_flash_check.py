"""Test L2 pulse polarity and opposite phase on the pinned native OFF routes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .l3_light_step_check import reporter_sensitivity
from .native_tm_flash_check import BLOCK_TICKS, DT_MS, FLOOR_MV, PARENT_SHA, digest
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .tm2_flash_check import frame
from .vs_visual_population import Anatomy


OBSERVATION_SHA = '1c9266f5c387a217013f8715a49f6351f78e9a9de9894a5ac2892b2a06cf6e36'
FLASH_TICKS = 200
END_TICKS = 2600  # include the full optical bin centered just before 250 ms
BIN_MS = 1000 / 120


def screen(vision, level):
    height, width, _ = vision.image_shape
    longitude = 360 * ((np.arange(width) + .5) / width - .5)
    latitude = 180 * (.5 - (np.arange(height) + .5) / height)
    visible = (np.abs(latitude[:, None]) <= 20) & (np.abs(longitude[None, :]) <= 35)
    rgb = frame(0, .5).left_rgb.copy()
    rgb[visible] = level
    rgb.flags.writeable = False
    return EyeFrame(0, rgb, rgb)


def enroll(anatomy, paths, l2_edges, fully_driven):
    retinal = {}
    with l2_edges.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            retinal.setdefault(int(row['l2_body_id']), set()).add(int(row['r16_body_id']))
    l2_sources = {}
    for pre, post, _ in paths['lamina_to_tm']:
        if anatomy.kind[post] == 'Tm1':
            l2_sources.setdefault(post, set()).add(pre)
    l2 = {body for sources in l2_sources.values() for body in sources if retinal[body] <= fully_driven}
    tm1 = {body for body, sources in l2_sources.items() if sources <= l2}
    receptors = {pre for body in l2 for pre in retinal[body]}
    if not l2 or not tm1:
        raise ValueError('screen did not fully cover a connected right R→L2→Tm1 population')
    return [('R1–R6', sorted(receptors)), ('L2', sorted(l2)), ('Tm1', sorted(tm1))]


def record(pilot, exposure):
    recovery = frame(FLASH_TICKS, .5)
    samples = []
    for tick in range(0, END_TICKS, BLOCK_TICKS):
        pilot.advance_held(tick, exposure if tick < FLASH_TICKS else recovery, 25., BLOCK_TICKS, induction=False)
        samples.append(pilot.last_trace['point_voltage'][:, len(MOTOR_BODIES):])
    return np.concatenate(samples)


def metrics(times, aligned):
    early = np.flatnonzero((times >= 0) & (times < 40))
    late = np.flatnonzero((times >= 40) & (times < 250))
    peak = early[aligned[early].argmax()]
    minimum = late[aligned[late].argmin()]
    signed_ratio = float(aligned[minimum] / aligned[peak]) if aligned[peak] > FLOOR_MV else None
    return {'peak': float(aligned[peak]), 'peak_time_ms': float(times[peak]),
            'post_flash_min': float(aligned[minimum]), 'post_flash_min_time_ms': float(times[minimum]),
            'signed_late_min_over_peak': signed_ratio,
            'opposite_phase_at_least_tenth_of_peak': signed_ratio is not None and signed_ratio <= -.1}


def bin_reporter(voltage, author_time_ms):
    # The stepwise trace is at the end of each 0.1 ms model tick. Average the
    # causal optical sensitivity trace over bins centered on author timestamps.
    vm = np.concatenate((np.zeros(1, dtype=voltage.dtype), voltage))
    observed = reporter_sensitivity(vm)[1:]
    edges = DT_MS * np.arange(len(observed) + 1)
    integral = np.concatenate(([0.], np.cumsum(observed) * DT_MS))
    start = np.interp(author_time_ms - BIN_MS / 2, edges, integral)
    stop = np.interp(author_time_ms + BIN_MS / 2, edges, integral)
    return (stop - start) / BIN_MS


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
        raise ValueError('different population parent or L2 author observation')
    parent = json.loads(parent_path.read_bytes())
    if parent['graph_sha256'] != GRAPH_ID or digest(paths_file) != parent['paths_sha256']:
        raise ValueError('different population routes')
    paths = json.loads(paths_file.read_bytes())
    target = loadmat(args.observation, variable_names=('meanResp', 't'))
    values, times = target['meanResp'], target['t'].reshape(-1) * 1000
    if values.shape != (2, 63) or times.shape != (63,) or not np.isfinite(values).all() or not np.allclose(times, BIN_MS * np.arange(63)):
        raise ValueError('expected 63 finite bins of both author conditions')
    author_time = np.round(times, 9)
    author_time = author_time[author_time < 250]
    author = {name: metrics(author_time, sign * -values[row, :len(author_time)])
              for row, (name, sign) in enumerate((('dark', 1), ('light', -1)))}
    if not all(row['opposite_phase_at_least_tenth_of_peak'] for row in author.values()):
        raise RuntimeError('the reference does not support the declared bipolar criterion')

    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray, dark, light = frame(0, .5), screen(vision, 0.), screen(vision, 1.)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    gray_drive, dark_drive, light_drive = (projector.project(eyes)[1] for eyes in (gray, dark, light))
    full_dark_drive = -vision.drive_max_mv * .5 * projector.metadata()['contrast_gain']
    full = np.isclose(dark_drive, full_dark_drive, atol=1e-12, rtol=0)
    if vision.identity != parent['receptor_identity'] or np.any(gray_drive) or not np.allclose(dark_drive, -light_drive):
        raise ValueError('wrong optical projection or non-symmetric contrast')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    groups = enroll(anatomy, paths, args.l2_edges, set(vision.body_ids[full].tolist()))
    del anatomy
    monitors = [body for _, bodies in groups for body in bodies]
    families = np.array([family for family, bodies in groups for _ in bodies])
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
                                 additional_ort_projections=paths['retina_to_l3'],
                                 tm2_projections=paths['lamina_to_tm'], t5_projections=paths['tm_to_t5'])
    del ctx
    try:
        if circuit.reference.dt != DT_MS or END_TICKS % BLOCK_TICKS or FLASH_TICKS % BLOCK_TICKS:
            raise ValueError('flash times do not match native runner blocks')
        result = {'schema': 'mukha.native-l2-20ms-flash.v1', 'graph_sha256': GRAPH_ID, 'graph_objects': len(circuit.body_ids),
                  'paths_sha256': parent['paths_sha256'], 'parent_sha256': PARENT_SHA, 'observation_sha256': OBSERVATION_SHA,
                  'program_sha256': digest(Path(__file__)), 'program_scope': 'isolated flash from common gray equilibrium',
                  'projector': projector.metadata(), 'native_dt_ms': DT_MS, 'flash_ms': FLASH_TICKS * DT_MS,
                  'counts': {family: len(bodies) for family, bodies in groups}, 'induction': False,
                  'reference_fluorescence_sign_aligned': author, 'physiological_acceptance': False}
        if args.preflight:
            print(json.dumps(result, allow_nan=False))
            return
        import torch

        result['gpu'] = torch.cuda.get_device_name()
        if circuit._cuda is None or 'RTX 3070' not in result['gpu']:
            raise RuntimeError('the native comparison requires local CUDA on RTX 3070')
        args.output.mkdir(exist_ok=False)
        pilot = circuit.make_pilot(monitor_bodies=monitors)
        initial = pilot.checkpoint()
        waves = {}
        for name, eyes in (('gray', gray), ('dark', dark), ('light', light)):
            pilot.restore(initial)
            waves[name] = record(pilot, eyes)
            print('Completed', name, flush=True)
        control = waves['gray']
        result['gray_max_drift_mv'] = float(np.abs(control - control[0]).max())
        result['engineering_pass'] = result['gray_max_drift_mv'] <= FLOOR_MV
        times_native = (1 + np.arange(END_TICKS)) * DT_MS
        result['native'] = {}
        for name, sign in (('dark', 1), ('light', -1)):
            delta = waves[name] - control
            row = result['native'][name] = {}
            for family, _ in groups:
                selected = delta[:, families == family]
                first = np.flatnonzero(np.any(np.abs(selected) > FLOOR_MV, axis=1))
                expected_delay_count = {'R1–R6': 0, 'L2': 1, 'Tm1': 2}[family]
                delayed = len(first) and first[0] >= expected_delay_count * circuit.reference.delay
                same_sign = -sign if family == 'R1–R6' else sign
                excursion = same_sign * selected.mean(axis=1)
                native = metrics(times_native, excursion)
                result['engineering_pass'] &= bool(delayed and native['peak'] > FLOOR_MV)
                row[family] = {'first_tick_zero_based': int(first[0]) if len(first) else None,
                               'point_voltage_mv': native,
                               'positive_kernel_optical_sensitivity_arbitrary_scale': metrics(author_time, bin_reporter(excursion, author_time)),
                               'opposite_sign_cell_count_after_40ms': int(np.sum(np.min(same_sign * selected[399:2499], axis=0) < -FLOOR_MV))}
        report = args.output / 'result.json'
        result['traces_sha256'] = None
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        partial = args.output / 'traces.partial.npz'
        np.savez_compressed(partial, bodies=np.asarray(monitors, dtype=np.int64), families=families, **waves)
        saved = args.output / 'traces.npz'
        partial.replace(saved)
        result['traces_sha256'] = digest(saved)
        final_report = args.output / 'result.tmp.json'
        final_report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        final_report.replace(report)
        if not result['engineering_pass']:
            raise RuntimeError('inspect the gray control and stimulus readout in the saved result')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
