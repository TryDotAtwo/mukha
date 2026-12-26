"""Follow equal reduced-field optical exposures in both orders on MaleCNS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .resident_ort_pilot import AdaptedFlightVision
from .resident_pilot import MOTOR_BODIES
from .resident_t5_relay import ResidentT5RelayCircuit
from .t5_path_anatomy import (CENTER_FIELD, EYE_SHAPE, GRAPH_ID, HIGH_FIELD, LOW_FIELD,
                              L2_TO_TM, PILOT_TM_TO_T5, T5_BODIES, T5_MONITOR_BODIES)


PULSE_TICKS = 25
TOTAL_TICKS = 130
EPS_MV = 1e-10
FIELDS = (LOW_FIELD, HIGH_FIELD, CENTER_FIELD)
ARMS = {'low': ('low', 'gray'), 'high': ('high', 'gray'), 'low_high': ('low', 'high'),
        'high_low': ('high', 'low'), 'low_high_cut': ('low', 'high')}


def optical_test_frames(vision, body_ids):
    """Remove shared center pixels, then match actual receptor input magnitudes."""
    if vision.image_shape != EYE_SHAPE:
        raise ValueError('optical test needs the pinned retinal sampling geometry')
    gray = np.full(vision.image_shape, .5, dtype=np.float32)
    gray.flags.writeable = False
    blank = EyeFrame(0, gray, gray)
    projector = AdaptedFlightVision(vision, blank, baseline_scope='uniform gray OFF pathway test')
    indices, _ = projector.project(blank)
    ids = body_ids[indices]
    rows = [np.flatnonzero(np.isin(ids, field.receptors)) for field in FIELDS]
    if [len(row) for row in rows] != [len(field.receptors) for field in FIELDS]:
        raise ValueError('optical test did not enroll all pinned field receptors')
    pixels = [sorted(set(field.pixels) - set(CENTER_FIELD.pixels)) for field in FIELDS[:2]]
    if set(pixels[0]) & set(pixels[1]) or not all(pixels):
        raise ValueError('optical field flashes must be independent')

    def darken(points, contrast):
        rgb = gray.copy()
        for r, c in points:
            rgb[r, c, :] = .5 - contrast
        rgb.flags.writeable = False
        return EyeFrame(0, gray, rgb)

    unit_contrasts = [.25, .25]
    magnitudes = [-float(projector.project(darken(points, amount))[1][row].mean())
                  for row, points, amount in zip(rows, pixels, unit_contrasts)]
    if min(magnitudes) <= 0:
        raise ValueError('low and high exposures must decrease their local receptor drive')
    contrasts = [.25 * min(magnitudes)/value for value in magnitudes]
    frames = dict(zip(('low', 'high'), (darken(points, amount) for points, amount in zip(pixels, contrasts))))
    projections = {label: [projector.project(frame)[1][row].tolist() for row in rows]
                   for label, frame in frames.items()}
    low, high = (np.mean(projections[label][j]) for j, label in enumerate(('low', 'high')))
    if abs(low-high) > 1e-7 or any(np.any(projections[label][j])
                                  for label, j in (('low', 1), ('high', 0), ('low', 2), ('high', 2))):
        raise ValueError('retinal exposures are no longer matched or isolated')
    frames['gray'] = blank
    return projector, frames, {'pixels': pixels, 'raw_darkening': contrasts,
                               'field_body_ids': [field.receptors for field in FIELDS],
                               'projected_drive_mv_per_tick': projections}


def analyze(traces, *, rest, delay):
    def peak(x):
        return np.max(x, axis=0).tolist()

    voltages = {label: trace['point_voltage'] for label, trace in traces.items()}
    cut = voltages['low_high_cut']
    active = voltages['low_high']
    t5_width = len(T5_BODIES)
    upstream_same = active[:, :-t5_width].tobytes() == cut[:, :-t5_width].tobytes()
    responses = {label: matrix[:, -t5_width:] - cut[:, -t5_width:]
                 for label, matrix in voltages.items()}
    measured = responses['low_high']
    expected = 3 * delay
    detectable = [np.flatnonzero(np.abs(column) >= EPS_MV).tolist() for column in measured.T]
    earliest = [rows[0] if rows else None for rows in detectable]
    no_early_signal = bool(np.all(np.abs(measured[:expected]) < EPS_MV))
    baseline = bool(np.all(np.abs(cut[:, -t5_width:] - rest) < EPS_MV))

    def shifted(x):
        return np.roll(x, PULSE_TICKS, axis=0)[:TOTAL_TICKS] * (np.arange(TOTAL_TICKS) >= PULSE_TICKS)[:, None]

    low, high = responses['low'], responses['high']
    observed = (measured, responses['high_low'])
    linear = (low + shifted(high), high + shifted(low))
    return {'engineering_pass': (upstream_same and baseline and no_early_signal and
                                 all(first is not None and first >= expected for first in earliest)),
            'upstream_unchanged_by_cut_bitwise': upstream_same, 'cut_stays_at_rest': baseline,
            'no_signal_before_causal_lower_bound': no_early_signal, 'causal_lower_bound_tick': expected,
            'first_detectable_tick_by_body': earliest, 'detectable_threshold_mv': EPS_MV,
            't5_peak_mv_by_arm': {label: peak(v) for label, v in responses.items()},
            't5_low_high_minus_high_low_peak_mv': (np.max(observed[0], axis=0) - np.max(observed[1], axis=0)).tolist(),
            't5_linear_order_peak_contrast_mv': (np.max(linear[0], axis=0) - np.max(linear[1], axis=0)).tolist(),
            't5_max_absolute_deviation_from_linear_sum_mv_by_order': [
                np.max(np.abs(obs - ref), axis=0).tolist() for obs, ref in zip(observed, linear)],
            'motor_spikes': {label: trace['spikes'][:, :len(MOTOR_BODIES)].sum(axis=0).tolist()
                             for label, trace in traces.items()}}


def run(args):
    body_path = args.graph_dir / 'body_ids.npy'
    body_ids = np.load(body_path, mmap_mode='r', allow_pickle=False)
    vision = FlightVision.from_files(args.receptor_table, body_path)
    projector, frames, stimulus = optical_test_frames(vision, body_ids)
    circuit = ResidentT5RelayCircuit(args.graph_dir, args.pairs, args.library_dir, args.boundary_dir,
                                    l1_edges=args.l1_edges, l2_edges=args.l2_edges, projector=projector)
    pilot = circuit.make_pilot(monitor_bodies=T5_MONITOR_BODIES)
    parent = pilot.checkpoint()
    traces = {}
    for name, (first, second) in ARMS.items():
        pilot.restore(parent)
        circuit.set_t5_enabled(name != 'low_high_cut')
        windows = []
        for frame, n in ((first, PULSE_TICKS), (second, PULSE_TICKS), ('gray', TOTAL_TICKS-2*PULSE_TICKS)):
            # A screen exposure supplies only two image arrays to the ordinary pilot.
            pilot.advance_held(circuit.tick, frames[frame], 25., n, induction=False)
            windows.append(pilot.last_trace)
        traces[name] = {key: np.concatenate([window[key] for window in windows]) for key in windows[0]}
        print(f't5 optic arm={name} tick={circuit.tick}', flush=True)
    artifact = args.output / 'pitch_traces.npz'
    np.savez_compressed(artifact, **{f'{name}_{key}': values for name, traceset in traces.items()
                                    for key, values in traceset.items()})
    result = {**analyze(traces, rest=circuit.reference.rest, delay=circuit.reference.delay),
              'scope': 'optical_off_excitation_to_t5_on_full_malecns', 'graph_sha256': GRAPH_ID,
              'monitor_body_ids_in_order': [*MOTOR_BODIES, *T5_MONITOR_BODIES], 't5_body_ids': T5_BODIES,
              'projector': projector.metadata(), 'tick_ms': circuit.reference.dt, 'pulse_ticks': PULSE_TICKS,
              'ticks_per_arm': TOTAL_TICKS, 'stimulus': stimulus, 'l2_tm_edges': L2_TO_TM,
              'tm_t5_edges': PILOT_TM_TO_T5,
              'config_sha256': [circuit.ort.config_sha256, circuit.lamina.config_sha256, circuit.t5.config_sha256],
              'trace_sha256': hashlib.sha256(artifact.read_bytes()).hexdigest(),
              'physiological_acceptance': False, 'learning_tested': False, 'induction': False}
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
    print(json.dumps({key: result[key] for key in ('engineering_pass', 'first_detectable_tick_by_body',
                                                   't5_peak_mv_by_arm', 'motor_spikes')}), flush=True)
    return 0 if result['engineering_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
