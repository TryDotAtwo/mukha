"""Bound an isolated two-edge right-T1 retention hypothesis using the saved probe.

The variables inverted here are effective contact multipliers at recall and
coincident postsynaptic voltage. This calculation adds no induction rule and
advances neither the full graph nor a lesson. See the accompanying protocol for
the movement-, exposure- and time-matched observations needed for acquisition.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .thermal_recruitment_boundary import peak


GRAPH = '9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad'
SYNC_RESULT = '6074019502a6495d53d1e3edf112fbd709582261a6497394951e234c5cde5169'
SYNC_TRACE = '2f9c72887df62db91ef8f64ad0f7f45ff351bbeee952329d302c8fbe5d1a85aa'
DT_S = 0.0001
REST_MV, THRESHOLD_MV = -52.0, -45.0
VOLTAGE_GAP_MV = THRESHOLD_MV - REST_MV
SENSOR, RELAY, MOTOR = 913052, 800549, 810098
SENSOR_TO_RELAY, SENSOR_TO_MOTOR, RELAY_TO_MOTOR = 7, 2, 128
DELAY, HARD_ISI, NATIVE_ORDINARY_ISI = 18, 22, 23
RECALL_DELAY_TICKS = 100_000


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_report(report):
    expected = {'graph_sha256': GRAPH, 'induction': False, 'held_actual_view': True,
                'stick_contact': False, 'dt_s': DT_S, 'ticks_per_branch': 200,
                'start_tick': 0, 'temperature_c': 25.0, 'trace_sha256': SYNC_TRACE}
    if any(report[field] != value for field, value in expected.items()):
        raise ValueError('unexpected scope or clock of frozen right-afferent experiment')


def motion_probe(report, data):
    node = report['readouts'].index(SENSOR)
    angle, cut = (data[branch + '_sensor'] for branch in ('moving_angle', 'moving_cut'))
    clock = np.arange(report['start_tick'], report['ticks_per_branch'])
    if not np.array_equal(angle[:, :3], cut[:, :3]) or not np.array_equal(angle[:, 0], clock):
        raise ValueError('mechanical angle and cut must share the physical trajectory and absolute clock')
    archived = data['moving_angle_point_voltage'] - data['moving_cut_point_voltage']
    drive = angle[:, 3] - cut[:, 3]
    gain = report['gain_mv_per_rad']
    expected_drive = gain * np.maximum(0, angle[:, 2] - report['reference_opening_rad'])
    if not np.allclose(drive, expected_drive, atol=1e-13, rtol=0) or not np.any(drive > 0):
        raise ValueError('could not recover the nonzero imposed sensory waveform')
    if any(np.any(data[branch + '_spikes'][:, node]) for branch in ('moving_angle', 'moving_cut')):
        raise ValueError('the frozen physical probe now contains an afferent spike')
    if any(np.any(data[branch + '_point_synapse'][:, node]) for branch in ('moving_angle', 'moving_cut')):
        raise ValueError('the finite waveform inversion assumes zero afferent synaptic trace')
    if not np.all(data['moving_cut_point_voltage'][:, node] == REST_MV):
        raise ValueError('the experimental cut afferent did not remain at rest')

    prepared = np.empty(len(drive))
    voltage = 0.0
    for tick, increment in enumerate(drive):
        prepared[tick] = math.exp(-.005) * voltage
        voltage = prepared[tick] + increment
    error = float(np.max(np.abs(archived[:, node] - prepared - drive)))
    if error > report['neural_comparison_atol']:
        raise ValueError(f'physical input recurrence disagrees by {error:g} mV')

    peak_index = int(np.argmax(prepared))
    threshold = VOLTAGE_GAP_MV / prepared[peak_index]
    return {'afferent_events': 0, 'max_prethreshold_mv_above_cut': float(prepared[peak_index]),
            'max_prethreshold_absolute_tick': int(clock[peak_index]), 'max_archive_fit_error_mv': error,
            'diagnostic_gain_mv_per_rad': gain,
            'min_gain_exclusive_mv_per_rad_for_first_spike_on_same_finite_waveform': float(gain * threshold),
            'event_driven_contact_transfer_can_influence_this_same_silent_probe': False}


def pulse_probe(report, data):
    readouts = report['readouts']
    sensor = readouts.index(SENSOR)
    spike_rows = np.flatnonzero(data['pulse_spikes'][:, sensor])
    if len(spike_rows) != 1 or np.any(data['sham_spikes'][:, sensor]):
        raise ValueError('the frozen positive control must contain one extra afferent spike')
    emission = int(spike_rows[0]) + report['start_tick']
    receipt = report['pulse_positive']
    if (emission != receipt['emit_tick'] or emission + DELAY != receipt['arrival_tick']
            or emission + DELAY + 1 != receipt['voltage_tick']):
        raise ValueError('pulse phase differs from the reference')
    ages = np.arange(report['ticks_per_branch']) + report['start_tick'] - emission - DELAY
    result = {}
    for target, contacts in ((RELAY, SENSOR_TO_RELAY), (MOTOR, SENSOR_TO_MOTOR)):
        node = readouts.index(target)
        if np.any(data['pulse_spikes'][:, node]) or np.any(data['sham_spikes'][:, node]):
            raise ValueError('cannot use the linear kernel after a target reset')
        expected = np.zeros(len(ages))
        active = ages > 0
        expected[active] = contacts * .02 / 3 * (np.exp(-.005 * ages[active]) - np.exp(-.02 * ages[active]))
        measured = data['pulse_point_voltage'][:, node] - data['sham_point_voltage'][:, node]
        error = float(np.max(np.abs(measured - expected)))
        if error > report['neural_comparison_atol']:
            raise ValueError(f'pulse response differs for {target} by {error:g} mV')
        pulse_peak = float(expected.max())
        result[str(target)] = {'contacts': contacts, 'peak_mv': pulse_peak, 'max_archive_fit_error_mv': error,
                               'min_effective_weight_multiplier_exclusive_from_rest': VOLTAGE_GAP_MV / pulse_peak,
                               'min_coincident_background_mv_above_rest_exclusive': VOLTAGE_GAP_MV - pulse_peak}
    return {'emitted_absolute_tick': emission, 'arrived_absolute_tick': emission + DELAY,
            'first_voltage_absolute_tick': emission + DELAY + 1, 'targets': result}


def optimistic_routes():
    result = {}
    for minimum_isi in (HARD_ISI, NATIVE_ORDINARY_ISI):
        unit = peak(1, minimum_isi)['peak_mv_above_rest']
        relay = SENSOR_TO_RELAY * unit
        motor = (SENSOR_TO_MOTOR + RELAY_TO_MOTOR) * unit
        result[str(minimum_isi)] = {
            'per_contact_mv': unit, 'afferent_to_relay_max_mv': relay,
            'direct_plus_relay_to_motor_max_mv': motor,
            'min_afferent_to_relay_multiplier_exclusive_from_rest': VOLTAGE_GAP_MV / relay,
            'min_relay_to_motor_multiplier_exclusive_from_rest': (VOLTAGE_GAP_MV / unit - SENSOR_TO_MOTOR)
            / RELAY_TO_MOTOR,
            'min_coincident_motor_background_mv_above_rest_exclusive': VOLTAGE_GAP_MV - motor,
        }
    return result


def analyse(report_path, trace_path):
    if sha(report_path) != SYNC_RESULT or sha(trace_path) != SYNC_TRACE:
        raise ValueError('expected the pinned full-MaleCNS physical right-afferent /1 output')
    report = json.loads(report_path.read_text(encoding='utf8'))
    validate_report(report)
    with np.load(trace_path, allow_pickle=False) as data:
        movement = motion_probe(report, data)
        pulse = pulse_probe(report, data)
    return {
        'scope': 'fixed input replay and first-spike bounds for two isolated ordinary right-T1 routes',
        'graph_sha256': GRAPH, 'source_sha256': sha(Path(__file__)), 'probe_report_sha256': SYNC_RESULT,
        'probe_trace_sha256': SYNC_TRACE, 'tick_s': DT_S, 'recall_delay_ticks_after_induction_off': RECALL_DELAY_TICKS,
        'named_site': {'afferent': SENSOR, 'premotor': RELAY, 'motor': MOTOR,
                       'afferent_to_premotor_csr_edge': 22464672, 'afferent_to_motor_csr_edge': 24258972,
                       'premotor_to_motor_csr_edge': 24258798},
        'measured_physical_waveform': movement, 'phase_verified_single_positive_event': pulse,
        'optimistic_ordinary_train_bounds_by_min_isi': optimistic_routes(),
        'limitations': ['isolated route calculations start from rest with no other inputs or pending arrivals',
                        'the optimistic two-input bound lets positive inputs align independently and indefinitely',
                        'weights, voltage thresholds and mode are the frozen artificial profile',
                        'input counts and timing during the observed acute probe do not constrain induction or decay'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = analyse(args.report, args.trace)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
