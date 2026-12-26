"""Run a fixed-input Gür luminance discrimination on the pinned MaleCNS graph."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_tm_grating_check import FLOOR_MV, SHAPE, left_paths
from .resident_lamina_ort_check import CONTRAST_GAIN
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_native_off_population import DT_MS, digest
from .vs_visual_population import Anatomy


SOURCE_SHA256 = '3af03f88e652a5c55ddfeca2937c19a661187e7cfc53862a642aa38abdaf8b54'
RECORDED_L2_MEMBER_SHA256 = 'ffc90b7319dd86a5af1b3322c3db35e5c826e0cf918f41b41e58f8818e636465'
FPS = 100
FRAME_TICKS = round(1000 / FPS / DT_MS)
PHASE_SECONDS = 4
INITIAL_BLANK_SECONDS = 4
PERIOD_DEG = 30
SCREEN_AZIMUTH_DEG = 20
APERTURE_DEG = 60
BLANK_NOMINAL = .30
TYPE_NAMES = ('L2', 'L3', 'Tm4', 'Tm9')
LEVEL_ORDER = (1, 3, 4, 2, 0)
PHASE_ORDER = ('drift', 'mean')


class GratingDisplay:
    def __init__(self, stimulus, *, background):
        self.photons = np.asarray(stimulus['common_estimated_photons_per_s_per_receptor'])
        nominal = np.asarray(stimulus['common_nominal_luminance'])
        if (self.photons.shape != (5,) or not np.all(np.diff(self.photons) > 0)
                or nominal.shape != (5,) or not nominal[0] <= BLANK_NOMINAL <= nominal[-1]):
            raise ValueError('unexpected Gür luminance calibration')
        self.rgb_per_photon_rate = .5 / self.photons[-1]
        self.means = self.photons * self.rgb_per_photon_rate
        self.blank = np.interp(BLANK_NOMINAL, nominal, self.means)
        self.background = background
        self.right = np.full(SHAPE, self.blank, dtype=np.float32)
        self.right.setflags(write=False)

        height, width, _ = SHAPE
        lon = (np.arange(width) + .5) * 360 / width - 180 - SCREEN_AZIMUTH_DEG
        lat = 90 - (np.arange(height) + .5) * 180 / height
        azimuth, elevation = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
        forward = np.cos(elevation) * np.cos(azimuth)
        border = forward * np.tan(np.deg2rad(APERTURE_DEG / 2))
        self.screen = ((forward > 0) & (abs(np.cos(elevation) * np.sin(azimuth)) <= border)
                       & (abs(np.sin(elevation)) <= border))
        # Use horizontal angular displacement relative to the center of the screen.
        self.screen_phase = 2 * np.pi * np.broadcast_to(lon, self.screen.shape)[self.screen] / PERIOD_DEG

    def blank_mean(self, level):
        return self.means[level] if self.background == 'matching' else self.blank

    def frame(self, level, phase, index, tick):
        left = self.right.copy()
        if phase == 'mean':
            left[self.screen] = self.blank_mean(level)
        elif phase == 'drift':
            cycle_phase = 2 * np.pi * (index % FPS) / FPS
            relative = 1 + np.sin(self.screen_phase - cycle_phase)
            left[self.screen] = (self.means[level] * relative)[:, None]
        else:
            raise ValueError(f'unknown phase {phase!r}')
        left.setflags(write=False)
        return EyeFrame(tick, left, self.right)


def optical_f1(display, vision, projector):
    carrier = np.exp(-2j * np.pi * np.arange(FPS) / FPS) * (2 / FPS)
    f1 = []
    for level in range(len(display.photons)):
        drive = np.stack([projector.project(display.frame(level, 'drift', frame, 0))[1]
                          for frame in range(FPS)])
        if np.any(drive[:, vision._right]):
            raise RuntimeError('the control eye received a drive')
        f1.append(np.abs(carrier @ drive))
    f1 = np.asarray(f1)
    active = f1[-1] > FLOOR_MV
    if (not active.any() or not (f1[:, active] > FLOOR_MV).all()
            or not np.allclose(f1[:, active], f1[-1, active] * (display.means / display.means[-1])[:, None],
                               atol=FLOOR_MV, rtol=3e-6)):
        raise RuntimeError('retinal drive does not preserve a common calibrated luminance scale')
    return f1, active


def column_groups(anatomy, matched, layout, l2_path, active_columns):
    with l2_path.open(encoding='utf8', newline='') as file:
        l2_pairs = {(int(row['r16_body_id']), int(row['l2_body_id'])) for row in csv.DictReader(file)}
    groups = defaultdict(lambda: {family: [] for family in TYPE_NAMES})
    for body, scope in matched.items():
        groups[tuple(scope['column'])][scope['family']].append(body)
    tm_count = len(groups)
    for body, family in layout.items():
        if family not in ('L2', 'L3'):
            continue
        weight = Counter()
        for pre, _, count in anatomy.inputs(body):
            column = anatomy.receptors.get(pre)
            if column and column[0] == 'L' and (family == 'L3' or (pre, body) in l2_pairs):
                weight[column] += count
        if weight:
            focal = min(weight, key=lambda col: (-weight[col], col))
            if focal in groups:
                groups[focal][family].append(body)
    eligible = {'/'.join(map(str, column)): cells for column, cells in sorted(groups.items())
                if column in active_columns and all(cells.values())}
    if not eligible:
        raise RuntimeError('no illuminated column with all four observed types')
    return eligible, tm_count


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'source', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--expected-gpu', default='NVIDIA GeForce RTX 3060')
    parser.add_argument('--background', choices=('author-blank', 'matching'), default='author-blank')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.source) != SOURCE_SHA256:
        raise ValueError('Gür evidence differs from its pinned extraction')
    experiment = json.loads(args.source.read_bytes())

    gpu = None
    if not args.preflight:
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name().casefold() != args.expected_gpu.casefold():
            raise RuntimeError(f'this run requires one CUDA device named {args.expected_gpu!r}')
        gpu = torch.cuda.get_device_name()

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    first, relay, matched, layout = left_paths(anatomy, args.l2_edges)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    display = GratingDisplay(experiment['stimulus'], background=args.background)
    baseline = EyeFrame(0, display.right, display.right)
    projector = AdaptedFlightVision(vision, baseline,
                                    baseline_scope='one uniform author-blank exposure for the whole sweep',
                                    contrast_gain=CONTRAST_GAIN)
    f1, active = optical_f1(display, vision, projector)
    active_columns = {anatomy.receptors[int(body)] for body in vision.body_ids[active]}
    groups, tm_count = column_groups(anatomy, matched, layout, args.l2_edges, active_columns)
    observed = sorted({body for cells in groups.values() for bodies in cells.values() for body in bodies})
    graph_objects, graph_pairs = len(anatomy.ids), len(anatomy.src)
    anatomy.inputs.cache_clear()
    del anatomy

    description = {
        'schema': 'mukha.native-gur-luminance-single-sweep.v1', 'source_sha256': SOURCE_SHA256,
        'program_sha256': digest(Path(__file__)), 'graph_sha256': GRAPH_ID, 'graph_objects': graph_objects,
        'graph_pairs': graph_pairs, 'gpu': gpu, 'induction': False, 'dt_ms': DT_MS, 'fps': FPS,
        'phases': list(PHASE_ORDER), 'phase_seconds': PHASE_SECONDS, 'initial_blank_seconds': INITIAL_BLANK_SECONDS,
        'level_order_zero_based': list(LEVEL_ORDER),
        'recorded_L2_epoch_member_sha256': RECORDED_L2_MEMBER_SHA256,
        'schedule_scope': 'initial complete five-level permutation from one L2 recording; nominal 4-second epochs',
        'background': args.background, 'blank_nominal_code': BLANK_NOMINAL, 'blank_rgb_mean': display.blank,
        'background_rgb_per_level': [display.blank_mean(level) for level in range(len(display.means))],
        'grating_rgb_mean_per_level': display.means.tolist(), 'grating_period_deg': PERIOD_DEG,
        'rgb_per_photon_rate': display.rgb_per_photon_rate, 'grating_motion_axis': 'left-eye horizontal azimuth',
        'screen_center_azimuth_deg': SCREEN_AZIMUTH_DEG, 'screen_aperture_deg': APERTURE_DEG,
        'projector': projector.metadata(), 'active_receptors': int(active.sum()),
        'matched_Tm_columns_before_aperture_and_lamina_filter': tm_count, 'four_type_columns': len(groups),
        'type_bodies': {family: sum(len(cells[family]) for cells in groups.values()) for family in TYPE_NAMES},
        'retinal_f1_min_median_max_mv_per_tick': np.quantile(f1[:, active], [0., .5, 1.], axis=1).T.tolist(),
        'experimental_fly_slopes_by_family': {
            family: experiment['groups'][family]['slopes_by_fly_per_log10_photons'] for family in TYPE_NAMES},
        'scope': 'one deterministic sweep; provisional optics and common linear photon-to-RGB mapping; no fit',
    }
    print(json.dumps(description, allow_nan=False), flush=True)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, additional_ort_projections=first, tm2_projections=relay,
                                 cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)
    del ctx
    try:
        if circuit.reference.dt != DT_MS or (circuit._cuda is None) != args.preflight:
            raise RuntimeError('unexpected circuit clock or execution backend')
        pilot = circuit.make_pilot(monitor_bodies=tuple(observed))
        pilot.advance_held(0, baseline, 25., 2 if args.preflight else FRAME_TICKS, induction=False)
        trace = pilot.last_trace['point_voltage'][:, len(MOTOR_BODIES):]
        if np.any(pilot.last_trace['spikes']) or np.ptp(trace, axis=0).max() > FLOOR_MV:
            raise RuntimeError('the common starting frame did not give a stationary reference')
        if args.preflight:
            tick = circuit.tick
            pilot.advance_held(tick, display.frame(4, 'drift', 0, tick), 25., 2, induction=False)
            print('preflight passed', flush=True)
            return
        reference = trace[0].copy()
        run_sweep(args.output, pilot, circuit, display, baseline, experiment, groups, observed, description, reference)
    finally:
        circuit.close()


def run_sweep(output, pilot, circuit, display, baseline, experiment, groups, observed, description, reference):
    from .gur_luminance_readout import LuminanceReadout

    readout = LuminanceReadout(observed, groups, display.photons, reference,
                               dt_ms=DT_MS, sample_stride_ticks=FRAME_TICKS,
                               level_order=LEVEL_ORDER, phase_order=PHASE_ORDER)
    output.mkdir()
    write_json(output / 'input.json', {**description, 'columns': groups, 'observed_body_ids': observed})
    started = time.monotonic()
    blank = np.empty((INITIAL_BLANK_SECONDS * FPS, len(observed)))
    blank[0] = reference
    for index in range(1, len(blank)):
        pilot.advance_held(circuit.tick, baseline, 25., FRAME_TICKS, induction=False)
        blank[index] = pilot.last_trace['point_voltage'][0, len(MOTOR_BODIES):]
    readout.consume_prehistory(blank, first_tick=0)
    np.savez_compressed(output / 'initial_blank.npz', body_ids=np.asarray(observed), first_tick=0,
                        voltage_mv=blank, reference_mv=reference)
    print(f'initial_blank cohort={len(observed)} tick={circuit.tick}', flush=True)
    for level in LEVEL_ORDER:
        for phase in PHASE_ORDER:
            samples = np.empty((PHASE_SECONDS * FPS, len(observed)))
            spikes = np.zeros(len(observed), dtype=np.int64)
            phase_start = circuit.tick
            for index in range(len(samples)):
                tick = circuit.tick
                eyes = display.frame(level, phase, index, tick)
                pilot.advance_held(tick, eyes, 25., FRAME_TICKS, induction=False)
                samples[index] = pilot.last_trace['point_voltage'][0, len(MOTOR_BODIES):]
                spikes += pilot.last_trace['spikes'][:, len(MOTOR_BODIES):].sum(axis=0, dtype=np.int64)
            readout.consume(level, phase, samples, first_tick=phase_start)
            np.savez_compressed(output / f'{level}_{phase}.npz', body_ids=np.asarray(observed),
                                first_tick=phase_start, voltage_mv=samples, spikes=spikes)
            print(f'level={level} phase={phase} cohort={len(observed)} tick={circuit.tick}', flush=True)
    result = {**description, 'readout': readout.finish(experiment), 'elapsed_wall_s': time.monotonic() - started,
              'initial_blank_peak_voltage_change_mv': float(np.abs(blank - reference).max()),
              'terminal_tick': circuit.tick, 'physiology_accepted': False}
    write_json(output / 'result.json', result)


if __name__ == '__main__':
    main()
