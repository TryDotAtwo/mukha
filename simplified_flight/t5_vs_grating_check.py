"""Compare the fixed local VS path on a moving grating and its frozen image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .flight_vision import _EyeSampler
from .t5_ct1_local import INPUT_SHA, T5, drivers, source_traces, voltage, wiring
from .t5_ct1_vs_replay import HOLD_TICKS, SIGNS, _measure, replay


WAVELENGTH_DEG = 30.
SPEED_DEG_S = 30.
START, STOP = 1000, 2000
ROWS = 2200
PHASES = (0., 90., 180., 270.)
WINDOWS = {'early': (START + 50, START + 100), 'whole': (START, STOP)}
SHAPE = (96, 192, 3)


def frames(rays, start_degrees):
    """Sample right-eye RGB frames at 1 kHz on the fixed retinal projection."""
    rows = 90. - (np.arange(SHAPE[0]) + .5) * (180. / SHAPE[0])
    sampler = _EyeSampler(rays, SHAPE)
    base_phase = rows * (360. / WAVELENGTH_DEG) + start_degrees

    def render(phase):
        light = (.5 + .5 * np.sin(np.deg2rad(base_phase + phase))).astype(np.float32)
        image = np.broadcast_to(light[:, None, None], SHAPE)
        return 1. - 2. * sampler.sample(image)

    step_deg = SPEED_DEG_S / WAVELENGTH_DEG * .360
    scan = np.stack([render(-t * step_deg) for t in range(STOP - START)])
    reverse = np.concatenate((scan[:1], scan[:0:-1]))
    if (not np.array_equal(scan[0], reverse[0]) or
            not np.allclose(scan.mean(axis=0), reverse.mean(axis=0), rtol=0., atol=1e-14) or
            np.array_equal(scan, reverse)):
        raise AssertionError('moving gratings must start at the same phase and have equal exposure')
    return {'up': scan, 'down': reverse, 'held': np.broadcast_to(scan[:1], scan.shape)}


def check(data):
    sources = data['sources']
    source_index = {body: i for i, body in enumerate(sources)}
    mapped = np.array([v['ray_deg'] is not None for v in sources.values()])
    rays = np.asarray([s['ray_deg'] for s in sources.values() if s['ray_deg'] is not None])
    families = np.array([s['family'] for s in sources.values()])
    paths = [wiring(data, t, source_index) for t in T5]
    rows = []
    for phase in PHASES:
        arm = {}
        for direction, scan in frames(rays, phase).items():
            input_contrast = np.zeros((ROWS, len(sources)))
            input_contrast[:, mapped] = np.concatenate((
                np.repeat(scan[:1], START, axis=0), scan, np.repeat(scan[:1], ROWS - STOP, axis=0)))
            tm = source_traces(input_contrast, families)
            t5 = np.column_stack([voltage(*drivers(tm, *path, 5., 20.), .15) for path in paths])
            # Use the common, settled stationary-grating baseline of each T5 source.
            # Start the previously adapted LPi/VS fixture with zero evoked drive.
            probe = np.vstack((np.zeros((START, len(T5))), t5[START:] - t5[START - 1]))
            out = replay(probe, lpi_to_vs=True)
            if np.any(out[:START * HOLD_TICKS]):
                raise AssertionError('downstream fixture moved before the stimulus')
            arm[direction] = out[:, 1]
        corrected = {key: r - arm['held'] for key, r in arm.items() if key != 'held'}
        rows.append({'phase_deg': phase,
                     'stationary_max_delta_mV': float(np.max(np.abs(arm['held']))),
                     'minus_stationary': {d: {k: _measure(v, w, SIGNS[d]) for k, w in WINDOWS.items()}
                                          for d, v in corrected.items()}})
    return {'schema': 'mukha.t5-vs-grating-diagnostic.v1',
            'scope': 'fixed four-cell engineering circuit under a matched angular stimulus',
            'graph_sha256': data['graph_sha256'], 'input_sha256': INPUT_SHA,
            'motion_start_stop_ms': (START, STOP), 'wavelength_deg': WAVELENGTH_DEG,
            'speed_deg_s': SPEED_DEG_S, 'phases': rows,
            'expected_sign_on_whole_window_for_all_phases': all(
                all(v['whole']['expected_mean_sign_above_numerical_floor']
                    for v in row['minus_stationary'].values()) for row in rows),
            'biological_acceptance': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slice', type=Path, required=True)
    args = parser.parse_args()
    raw = args.slice.read_bytes()
    if sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError('wrong anatomical and retinal slice')
    print(json.dumps(check(json.loads(raw)), indent=2, allow_nan=False))
