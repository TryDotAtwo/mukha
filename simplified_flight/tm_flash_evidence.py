"""Source-pinned Fig. 3 saline flash observations from Kohn and Portes et al.

The repository contains the authors' sweep-averaged somatic voltage exports.
The default command extracts only the three calibration durations. The sealed
80 ms duration requires a prediction receipt and a separate output file.
"""

import argparse
import hashlib
import importlib
import io
import json
from pathlib import Path
import pickle
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np


REPOSITORY = 'https://gitlab.com/rbehnialab/flexible-filtering'
PROJECT_API = 'https://gitlab.com/api/v4/projects/rbehnialab%2Fflexible-filtering'
REVISION = 'ecc7703e506d7491d01532e9e339f2246648447f'
SOURCES = {
    'Tm1': (22_803_124, '991d9ad61ad78c4a73290457b087d4c471de8a2177b52efa68e931bb0427670e'),
    'Tm9': (20_402_866, '88b099d0b69dcc6952d6021f9b668307f537507c883ebaa8167a77d5314d4762'),
}
CALIBRATION_DURATIONS_MS = (20, 40, 160)
WITHHELD_DURATIONS_MS = (80,)
SAMPLE_INTERVAL_S = 0.0002
OBSERVATION_END_MS = 400
PEAK_END_MS = 100
TROUGH_AFTER_OFFSET_MS = 200


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def source_path(cell_type):
    return f'data/KohnPortes2021/{cell_type}_flash_dict.pickle'


def fetch_source(cell_type, cache):
    size, digest = SOURCES[cell_type]
    file_url = f'{PROJECT_API}/repository/files/{quote(source_path(cell_type), safe="")}/raw?ref={REVISION}'
    cached = cache / Path(source_path(cell_type)).name if cache is not None else None
    if cached is not None and cached.exists():
        if cached.stat().st_size != size:
            raise ValueError(f'cached length differs for {cell_type}')
        data = cached.read_bytes()
    else:
        request = Request(file_url, headers={'Accept-Encoding': 'identity'})
        with urlopen(request, timeout=30) as response:
            length = response.headers.get('Content-Length')
            if response.status != 200 or (length is not None and int(length) != size):
                raise ValueError(f'upstream length or status differs for {cell_type}')
            data = response.read(size + 1)
    if len(data) != size or sha256(data) != digest:
        raise ValueError(f'bytes do not match pinned {cell_type} source')
    if cached is not None and not cached.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
            temporary.write(data)
            staged = Path(temporary.name)
        staged.replace(cached)
    return data


class NumericUnpickler(pickle.Unpickler):
    """Permit only the numerical constructors used by these verified files."""

    def find_class(self, module, name):
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name in ('_reconstruct', 'scalar'):
            return getattr(importlib.import_module('numpy._core.multiarray'), name)
        if module in ('numpy.core.numeric', 'numpy._core.numeric') and name == '_frombuffer':
            return importlib.import_module('numpy._core.numeric')._frombuffer
        raise pickle.UnpicklingError(f'prohibited pickle global {module}.{name}')


def read_exports(data, cell_type):
    """Verify provenance before any pickle operation; reject a second payload."""
    size, digest = SOURCES[cell_type]
    if len(data) != size or sha256(data) != digest:
        raise ValueError(f'unverified {cell_type} bytes')
    stream = io.BytesIO(data)
    values = NumericUnpickler(stream).load()
    if stream.read(1) or type(values) is not dict or not all(isinstance(k, str) for k in values):
        raise ValueError('unexpected top-level flash export type')
    return values


def voltage_array(values, dimensions):
    values = np.asarray(values)
    if values.ndim != dimensions or values.dtype.kind != 'f' or not np.isfinite(values).all():
        raise ValueError('expected finite floating-point voltage samples')
    return values.astype(np.float64, copy=False)


def summarize_trace(trace_mv, time_ms, duration_ms):
    onset_reference_mv = float(trace_mv[0])
    relative = trace_mv - onset_reference_mv
    early = np.flatnonzero((time_ms >= 0) & (time_ms < PEAK_END_MS))
    after = np.flatnonzero((time_ms >= duration_ms) & (time_ms < duration_ms + TROUGH_AFTER_OFFSET_MS))
    peak = early[np.argmax(relative[early])]
    trough = after[np.argmin(relative[after])]
    return {'stored_onset_mv': onset_reference_mv,
            'early_peak_time_ms': float(time_ms[peak]),
            'early_peak_relative_to_onset_mv': float(relative[peak]),
            'post_offset_min_time_ms': float(time_ms[trough]),
            'post_offset_min_latency_ms': round(float(time_ms[trough]) - duration_ms, 9),
            'post_offset_min_relative_to_onset_mv': float(relative[trough])}


def extract_condition(export, duration_ms):
    condition = f'FFF_uniform_{duration_ms}msimpulse_10int saline'
    record = export[condition]
    if type(record) is not dict or set(record) != {'mean', 'std', 'n', 'sampling_rate', 'all'}:
        raise ValueError(f'unexpected schema for {condition}')
    dt = float(record['sampling_rate'])
    saved_n = int(record['n'])
    mean = voltage_array(record['mean'], 1)
    std = voltage_array(record['std'], 1)
    traces = voltage_array(record['all'], 2)
    stop = round(OBSERVATION_END_MS / (1000 * SAMPLE_INTERVAL_S))
    if (not np.isclose(dt, SAMPLE_INTERVAL_S, atol=1e-10, rtol=0) or len(mean) < stop or
            mean.shape != std.shape or len(mean) != traces.shape[1] or not 0 < saved_n <= len(traces) or
            np.any(std < 0)):
        raise ValueError(f'inconsistent time axis or recording array for {condition}')
    if (not np.allclose(traces.mean(axis=0), mean, atol=1e-8, rtol=1e-6) or
            not np.allclose(traces.std(axis=0), std, atol=1e-8, rtol=1e-6)):
        raise ValueError(f'archive mean or SD differs from stored traces for {condition}')
    time_ms = np.round(np.arange(stop) * 1000 * SAMPLE_INTERVAL_S, 9)
    mean_mv = mean[:stop] * 1000
    std_mv = std[:stop] * 1000
    traces_mv = traces[:, :stop] * 1000
    tail_count = round(5 / SAMPLE_INTERVAL_S)
    tail_mv = traces[:, -tail_count:].mean(axis=1) * 1000 if traces.shape[1] >= tail_count else None
    return {
        'duration_ms': duration_ms,
        'source_condition': condition,
        'recording_count_reported': saved_n,
        'sweep_averaged_trace_count': len(traces),
        'source_samples_per_trace': len(mean),
        'source_sample_interval_s': dt,
        'observation_samples': stop,
        'mean_mv': mean_mv.tolist(),
        'sd_mv': std_mv.tolist(),
        'sweep_averaged_traces_mv': traces_mv.tolist(),
        'mean_observation': summarize_trace(mean_mv, time_ms, duration_ms),
        'per_trace_observations': [summarize_trace(trace, time_ms, duration_ms) for trace in traces_mv],
        'last_5_s_mean_per_trace_mv': None if tail_mv is None else tail_mv.tolist(),
    }


def extract(cache=None, *, withheld_prediction_sha256=None):
    durations = CALIBRATION_DURATIONS_MS if withheld_prediction_sha256 is None else WITHHELD_DURATIONS_MS
    measurements = {}
    provenance = {}
    for cell_type, (size, digest) in SOURCES.items():
        data = fetch_source(cell_type, cache)
        export = read_exports(data, cell_type)
        del data
        measurements[cell_type] = [extract_condition(export, duration) for duration in durations]
        provenance[cell_type] = {'path': source_path(cell_type), 'bytes': size, 'sha256': digest}
    return {
        'schema': 'mukha.tm-flash-somatic-voltage.v1',
        'source': {'doi': '10.1016/j.cub.2021.09.061', 'repository': REPOSITORY, 'revision': REVISION,
                   'files': provenance,
                   'extraction_code': 'analysis/flash_analysis.py',
                   'extraction_code_sha256': '7d6e049dee702dcda285443f66a5b8687426233ecd7f7687a6e768900769c27a',
                   'figure_notebook': 'figures/Fig3-FlashResponses.ipynb',
                   'figure_notebook_sha256': '3031a2ce62c0d13ec98cbb7c0be6f86d291d5754dfea2cd9e89db7add2862a62'},
        'split': {'calibration_ms': CALIBRATION_DURATIONS_MS, 'withheld_ms': WITHHELD_DURATIONS_MS,
                  'released_ms': durations, 'withheld_prediction_sha256': withheld_prediction_sha256,
                  'unit': 'stimulus duration; source omits recording and animal IDs'},
        'study_protocol': {'bath': 'saline', 'stimulus': 'full-field dark flash', 'contrast_weber': -1,
                           'stimulus_interval_s': 10, 'nominal_sweeps_per_recording': 4},
        'observer': {'signal': 'sweep-averaged whole-cell somatic voltage', 'voltage_unit': 'mV',
                     'time_ms': {'start': 0, 'stop_exclusive': OBSERVATION_END_MS,
                                 'step': 1000 * SAMPLE_INTERVAL_S,
                                 'reference': 'first sample of author photodiode-triggered crop'},
                     'baseline': 'pre-stimulus samples and absolute Vm unavailable; signed observables '
                                 'relative to each first stored sample; raw author values retained',
                     'early_peak_window_ms': [0, PEAK_END_MS],
                     'post_offset_min_window_ms': [0, TROUGH_AFTER_OFFSET_MS],
                     'windows_right_exclusive': True,
                     'inference_limit': 'Does not measure local release, CT1, or animal-matched treatment effects.'},
        'measurements': measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Write a new JSON result here')
    parser.add_argument('--cache', type=Path, help='Optional directory for SHA-verified public source bytes')
    parser.add_argument('--withheld-prediction', type=Path, help='Frozen 80-ms prediction artifact to bind')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists; choose a new path')
    prediction_hash = None
    if args.withheld_prediction is not None:
        prediction = args.withheld_prediction.read_bytes()
        if not prediction:
            parser.error('prediction artifact is empty')
        prediction_hash = sha256(prediction)
    result = extract(args.cache, withheld_prediction_sha256=prediction_hash)
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
