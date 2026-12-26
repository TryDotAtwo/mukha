"""Score the frozen Tm prediction on the withheld 80 ms stimulus duration."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .tm_flash_evidence import extract, sha256, summarize_trace
from .tm_flash_filter import CALIBRATION_SHA256, load_calibration


PREDICTION_SHA = '24c78837e28e8f6db24f460c0f9b8bc32014f6410f0ed422c4b1a97181f8fa49'
CALIBRATION_MEANS_SHA = 'da6f9b11619c5fbf3df10f2043d190410e90fb866596d0e747af6a0eb347cc14'
DURATION_MS = 80.
TRAINING_KEYS = ('Tm1_40', 'Tm1_160', 'Tm9_40', 'Tm9_160')


def pack_calibration(original):
    _, times, training = load_calibration(original)
    arrays = {f'{family}_{duration}': records[duration][1].mean(axis=0)
              for family, records in training.items() for duration in (40, 160)}
    stream = BytesIO()
    np.savez_compressed(stream, time_ms=times, **arrays)
    return stream.getvalue()


def score(calibration_path, prediction_path, out):
    raw_prediction = prediction_path.read_bytes()
    if sha256(raw_prediction) != PREDICTION_SHA:
        raise ValueError('the 80 ms prediction must match the frozen fit')
    prediction = json.loads(raw_prediction)
    means = calibration_path.read_bytes()
    if sha256(means) != CALIBRATION_MEANS_SHA:
        raise ValueError('compact calibration differs from the frozen stimulus split')
    with np.load(BytesIO(means), allow_pickle=False) as archived:
        times = archived['time_ms']
        if (set(archived.files) != {'time_ms', *TRAINING_KEYS} or
                not np.array_equal(times, np.round(np.arange(2000) * .2, 9))):
            raise ValueError('wrong compact calibration arrays')
        training = {k: archived[k] for k in TRAINING_KEYS}
    if any(v.shape != times.shape or v.dtype != np.float64 or not np.isfinite(v).all()
           for v in training.values()):
        raise ValueError('wrong compact calibration trace')
    comparators = {}
    for family in ('Tm1', 'Tm9'):
        y40 = training[f'{family}_40']
        y160 = training[f'{family}_160']
        shift = int(round(40. / (times[1] - times[0])))
        comparators[family] = {
            'two_gamma': np.asarray(prediction['families'][family]['prediction']['trace_relative_to_onset_mv']),
            'log_duration_interpolation': .5 * (y40 + y160),
            'compose_two_40ms_LTI': y40 + np.pad(y40[:-shift], (shift, 0)),
        }
    # Preserve predictions and the comparison rule before opening the source.
    freeze = {
        'schema': 'mukha.tm-flash-80ms-transfer-freeze.v1',
        'fit_sha256': PREDICTION_SHA,
        'calibration_source_sha256': CALIBRATION_SHA256,
        'calibration_means_sha256': sha256(means),
        'evaluator_sha256': sha256(Path(__file__).read_bytes()),
        'rule': 'The frozen two-gamma model must reduce waveform RMSE versus log-duration interpolation '
                'for each family. Peak, latency and post-offset minima are reported separately.',
        'time_ms': times.tolist(),
        'prediction_mv': {family: {k: p.tolist() for k, p in v.items()}
                          for family, v in comparators.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'tm_flash_transfer_freeze.json'
    write(path, freeze)
    held = extract(withheld_prediction_sha256=PREDICTION_SHA)
    write(out / 'tm_flash_80ms_observation.json', held)
    result = {
        'schema': 'mukha.tm-flash-80ms-transfer-result.v1',
        'freeze_sha256': sha256(path.read_bytes()),
        'observation_sha256': sha256((out / 'tm_flash_80ms_observation.json').read_bytes()),
        'known_animal_independence': False,
        'family_results': {},
    }
    for family, traces in comparators.items():
        observation, = held['measurements'][family]
        if observation['duration_ms'] != DURATION_MS or observation['observation_samples'] != len(times):
            raise ValueError('the held-out time axis or duration differs')
        observed = np.asarray(observation['sweep_averaged_traces_mv'])
        observed -= observed[:, :1]
        mean = observed.mean(axis=0)
        rmse = {name: float(np.sqrt(np.mean((mean - estimate)**2))) for name, estimate in traces.items()}
        baseline = rmse['log_duration_interpolation']
        result['family_results'][family] = {
            'source_recording_count': observation['recording_count_reported'],
            'sweep_average_count': len(observed),
            'observed': summarize_trace(mean, times, DURATION_MS),
            'rmse_mv': rmse,
            'fit_expected_rmse_reduction': float(1 - rmse['two_gamma'] / baseline) if baseline else None,
            'fit_better_than_interpolation': rmse['two_gamma'] < baseline,
            'fit_rmse_across_sweep_averages_mv': np.sqrt(np.mean((traces['two_gamma'] - observed)**2, axis=1)).tolist(),
            'predicted': summarize_trace(traces['two_gamma'], times, DURATION_MS),
        }
    result['better_than_interpolation_for_both_families'] = all(
        v['fit_better_than_interpolation'] for v in result['family_results'].values())
    write(out / 'tm_flash_transfer_result.json', result)


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('calibration', 'prediction', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    score(args.calibration, args.prediction, args.out)
