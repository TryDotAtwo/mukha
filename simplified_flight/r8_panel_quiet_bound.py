"""Bound any ordering or repetition of the measured panel frames from quiet rest."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .r8_panel_vision import R8PanelVision
from .resident_r8_panel_check import GRADED_PARAMETERS


def bound(body_ids, registration, frames_path, panel_report, resident_result):
    panel = json.loads(panel_report.read_bytes())
    if sha256(frames_path.read_bytes()).hexdigest() != panel['frames_sha256']:
        raise ValueError('the frame bytes differ from the accepted panel check')
    run_bytes = resident_result.read_bytes()
    run = json.loads(run_bytes)
    if not run['engineering_pass'] or run['graded'] != GRADED_PARAMETERS:
        raise ValueError('the live resident probe has a different graded profile')
    config = run['projector']
    lenses = dict(zip(config['body_ids'], config['lenses']))
    from .r8_panel_vision import R8_BODIES

    with np.load(frames_path, allow_pickle=False) as frames:
        camera = lambda key: SimpleNamespace(right_rgb=frames[key])
        vision = R8PanelVision(body_ids, registration, camera('angle_+0'),
                               lenses=tuple(lenses[body] for body in R8_BODIES),
                               gain_mv_per_tick=config['gain_mv_per_tick'])
        baseline = np.asarray(config['neutral_radiance'])
        measured = {key: (vision.radiance(camera(key)) - baseline) * config['gain_mv_per_tick']
                    for key in frames.files}
    rows = np.stack([*measured.values(), *(arm['drive_in_graph_order_mv_per_tick']
                                            for arm in run['exposures'].values())])
    dt, a, rest, threshold = .1, math.exp(-.1 / 20), -52., -45.
    reversal = GRADED_PARAMETERS['chloride_mv']
    if reversal <= threshold:
        raise ValueError('the upper bound assumes the proposed excitatory reversal')

    max_drive = np.maximum(0., rows.max(axis=0))
    r8_upper_mv = rest + max_drive / (1. - a)
    ceiling_release = .5 + .5 * np.tanh(.5 * (r8_upper_mv - rest) / GRADED_PARAMETERS['rise_mv'])
    route = {pre: (post, contacts) for pre, post, edge, contacts in run['replacement_edges']}
    results = []
    for i, body_id in enumerate(config['body_ids']):
        post, contacts = route[body_id]
        ceiling_g = GRADED_PARAMETERS['max_rate_per_contact_ms'] * contacts
        baseline_h = -math.expm1(-dt * .5 * ceiling_g)
        h = -math.expm1(-dt * ceiling_release[i] * ceiling_g)
        # With ordinary routes silent, delayed samples and the two stable
        # filters stay below this release ceiling. The target update before
        # threshold remains a monotone affine map around compensated rest.
        mi15_upper = rest + (h - baseline_h) * (reversal - rest) / (1. - (1. - h) * a)
        results.append({'r8': body_id, 'mi15': post, 'max_signed_point_drive_mv': float(max_drive[i]),
                        'r8_upper_mv': float(r8_upper_mv[i]), 'mi15_upper_mv': mi15_upper})
    all_below = all(max(row['r8_upper_mv'], row['mi15_upper_mv']) < threshold for row in results)
    return {'scope': 'quiet initialization, only the candidate R8 input, any repeat/order of the listed static panel exposures',
            'resident_result_sha256': sha256(run_bytes).hexdigest(), 'frames_sha256': panel['frames_sha256'],
            'held_frames': sorted(measured), 'initial_case_frames': list(run['exposures']),
            'threshold_mv': threshold, 'first_spike_excluded': all_below, 'bounds': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('body-ids', 'registration', 'frames', 'panel-report', 'resident-result', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = bound(args.body_ids, args.registration, args.frames, args.panel_report, args.resident_result)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['bounds'])
