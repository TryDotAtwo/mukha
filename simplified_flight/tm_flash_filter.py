"""Freeze an 80 ms Tm1/Tm9 prediction using the three preselected flash durations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares

from .tm_flash_evidence import CALIBRATION_DURATIONS_MS, WITHHELD_DURATIONS_MS, summarize_trace


CALIBRATION_SHA256 = '936cbab9d30a79d340d34b7a0b11f9fe11fbba70506a7d6094109d42279f3afc'
PARAMETERS = ('fast_gain_mv', 'slow_gain_mv', 'fast_tau_ms', 'slow_tau_ms', 'delay_ms')
LOWER_BOUNDS = (0., -500., 3., 120., 0.)
UPPER_BOUNDS = (150., 500., 119.9, 1500., 60.)
INITIALIZERS = (
    (20., -10., 10., 170., 15.),
    (20., 10., 35., 250., 5.),
    (35., -50., 40., 500., 0.),
    (15., 50., 24., 500., 24.),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def step(t, tau):
    """Integral of a causal unit-area two-stage gamma impulse."""
    x = np.maximum(t, 0.) / tau
    return -np.expm1(-x) - x * np.exp(-x)


def pulse_response(time_ms, duration_ms, parameters):
    fast_gain, slow_gain, fast_tau, slow_tau, delay_ms = parameters
    since_onset = time_ms - delay_ms
    since_offset = since_onset - duration_ms
    return (fast_gain * (step(since_onset, fast_tau) - step(since_offset, fast_tau)) +
            slow_gain * (step(since_onset, slow_tau) - step(since_offset, slow_tau)))


def load_calibration(path):
    contents = path.read_bytes()
    if sha256(contents) != CALIBRATION_SHA256:
        raise ValueError('expected only the pinned 20, 40 and 160 ms observations')
    evidence = json.loads(contents)
    if tuple(evidence['split']['released_ms']) != CALIBRATION_DURATIONS_MS:
        raise ValueError('unexpected source split')
    axis = evidence['observer']['time_ms']
    count = round((axis['stop_exclusive'] - axis['start']) / axis['step'])
    time_ms = np.round(axis['start'] + axis['step'] * np.arange(count), 9)
    inputs = {}
    for family, records in evidence['measurements'].items():
        if tuple(row['duration_ms'] for row in records) != CALIBRATION_DURATIONS_MS:
            raise ValueError('a family is missing a selected duration')
        conditions = {}
        for row in records:
            traces = np.asarray(row['sweep_averaged_traces_mv'], dtype=np.float64)
            if (traces.shape != (row['sweep_averaged_trace_count'], count) or
                    not np.isfinite(traces).all() or count < 2):
                raise ValueError('unexpected sweep-averaged trace arrays')
            conditions[row['duration_ms']] = (row['recording_count_reported'], traces - traces[:, :1])
        inputs[family] = conditions
    if set(inputs) != {'Tm1', 'Tm9'}:
        raise ValueError('expected both Tm1 and Tm9')
    return evidence, time_ms, inputs


def fit_family(time_ms, data):
    means = {duration: traces.mean(axis=0) for duration, (_, traces) in data.items()}
    total_samples = len(time_ms) * len(data)

    # Squared residuals to the mean and averaged squared residuals to every
    # subrecord differ by observed variance, which is constant in the fit.
    def residual(parameters):
        return np.concatenate([pulse_response(time_ms, duration, parameters) - values
                               for duration, values in means.items()]) / np.sqrt(total_samples)

    candidates = [least_squares(residual, guess, bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
                                x_scale='jac', max_nfev=500, ftol=1e-10, xtol=1e-10, gtol=1e-10)
                  for guess in INITIALIZERS]
    converged = [candidate for candidate in candidates if candidate.success]
    if not converged:
        raise RuntimeError('no successful calibration optimizer result')
    chosen = min(converged, key=lambda candidate: candidate.cost)
    parameters = chosen.x

    diagnostics = []
    for duration, (n, traces) in data.items():
        prediction = pulse_response(time_ms, duration, parameters)
        mean = means[duration]
        error = prediction - traces
        diagnostics.append({
            'duration_ms': duration,
            'reported_recording_count': n,
            'sweep_averaged_trace_count': len(traces),
            'mean_waveform_rmse_mv': float(np.sqrt(np.mean((prediction - mean)**2))),
            'subrecord_rmse_mv': np.sqrt(np.mean(error**2, axis=1)).tolist(),
            'observed_subrecord_mean_observation': summarize_trace(mean, time_ms, duration),
            'modeled_observation': summarize_trace(prediction, time_ms, duration),
        })

    duration, = WITHHELD_DURATIONS_MS
    prediction_80 = pulse_response(time_ms, duration, parameters)
    at_limit = [name for name, value, lower, upper in zip(PARAMETERS, parameters, LOWER_BOUNDS, UPPER_BOUNDS)
                if min(value - lower, upper - value) <= 1e-5 * (upper - lower)]
    return {
        'params': dict(zip(PARAMETERS, parameters.tolist())),
        'parameters_near_bound': at_limit,
        'calibration_equal_duration_rmse_mv': float(np.sqrt(2 * chosen.cost)),
        'start_diagnostics': [{'success': bool(candidate.success), 'status': int(candidate.status),
                               'objective_rmse_mv': float(np.sqrt(2 * candidate.cost)),
                               'evaluations': int(candidate.nfev)} for candidate in candidates],
        'calibration_diagnostics': diagnostics,
        'prediction': {'duration_ms': duration, 'trace_relative_to_onset_mv': prediction_80.tolist(),
                       'observation': summarize_trace(prediction_80, time_ms, duration)},
    }


def freeze(calibration_path):
    evidence, time_ms, inputs = load_calibration(calibration_path)
    return {
        'schema': 'mukha.tm-flash-80ms-prediction.v1',
        'calibration_input': {'name': calibration_path.name, 'sha256': CALIBRATION_SHA256,
                              'durations_ms': CALIBRATION_DURATIONS_MS, 'source': evidence['source']},
        'observer': evidence['observer'],
        'code': {'file': Path(__file__).name, 'sha256': sha256(Path(__file__).read_bytes()),
                 'numpy': np.__version__, 'scipy': scipy.__version__},
        'model': {
            'kernel': 'Sum of two unit-area causal gamma(2) modes, convolved with a unit rectangular '
                      'input of nominal duration and a common fitted delay within each family.',
            'bounds': dict(zip(PARAMETERS, zip(LOWER_BOUNDS, UPPER_BOUNDS))),
            'initializers': INITIALIZERS,
            'loss': 'Mean squared error with equal duration, equal subrecord within duration, '
                    'and equal sample weights at 0.2 ms through 399.8 ms.',
            'baseline': 'Subtract each archived subrecord first sample. One shared delay and amplitude '
                        'pair per family, with no duration-specific amplitude or intercept.',
            'limits': 'A held-out protocol duration is not an independent animal. Fit modes describe '
                      'somatic voltage in this paradigm. Local release and CT1 remain unmeasured.',
        },
        'families': {family: fit_family(time_ms, data) for family, data in inputs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists; choose a new path')
    prediction = freeze(args.calibration)
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(prediction, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
