"""Render mirrored physical attitude cues at a common measured gaze."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .binocular_native_replay import EXPOSURES, FLOOR_MV, HOLD
from .binocular_reafference_check import T5_PARENT_SHA, fly_prefix, render
from .cockpit import Pose
from .flight_vision import FlightVision
from .native_t5_check import read_bytes, same_bytes
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision
from .right_pitch_train_check import _cockpit
from .vs_native_off_population import digest


NAMES = ('zero', 'positive', 'negative')
SIGN = np.array([0., 1., -1.])
BASELINE_TICKS, RAMP_TICKS = 1000, 3200
ANGLE_DEG = 8.
DT_MS = .1


def archived_gaze(args, reference):
    if args.gaze_result is None and args.gaze_result_sha256 is None and args.gaze is None:
        return None
    if not all((args.gaze_result, args.gaze_result_sha256, args.gaze)):
        raise ValueError('--gaze-result, --gaze-result-sha256 and --gaze must be supplied together')

    report = json.loads(read_bytes(args.gaze_result, args.gaze_result_sha256))
    if not isinstance(report, dict) or report.get('schema') != 'mukha.binocular-gaze-envelope.v1':
        raise ValueError('expected a v1 binocular gaze envelope')
    projector = report['projector']
    if (projector['vision_identity'] != reference['vision_identity']
            or projector['contrast_gain'] != reference['contrast_gain']
            or report['pitch_deg'] != [0., ANGLE_DEG, -ANGLE_DEG]):
        raise ValueError('archived gaze projector or pitch scope differs')
    if args.gaze not in report['gazes']:
        raise ValueError(f'no reached gaze named {args.gaze!r} in the pinned envelope')

    row = report['gazes'][args.gaze]
    origins = np.asarray(row['camera_origin_mm'], dtype=np.float64)
    rotations = np.asarray(row['camera_rotation'], dtype=np.float64)
    if (origins.shape != (2, 3) or rotations.shape != (2, 3, 3)
            or not np.isfinite(origins).all() or not np.isfinite(rotations).all()
            or not np.any(origins, axis=1).all() or np.array_equal(origins[0], origins[1])
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), rtol=0., atol=1e-8)
            or not np.allclose(np.linalg.det(rotations), 1., rtol=0., atol=1e-8)):
        raise ValueError('archived gaze must contain two distinct, finite rigid eye poses')

    preparation = report['neck_preparation']
    tick = row['body_tick']
    if type(tick) is not int or tick != preparation['start_tick'] + preparation['pulse_ticks']:
        raise ValueError('archived gaze tick differs from its physical neck preparation')
    pose = tuple(Pose(tuple(origin), tuple(map(tuple, rotation)))
                 for origin, rotation in zip(origins.tolist(), rotations.tolist(), strict=True))
    provenance = {'kind': 'archived mechanically reached gaze', 'gaze': args.gaze,
                  'gaze_result_sha256': args.gaze_result_sha256, 'neck_preparation': preparation,
                  'command': row['command'], 'neck_rad': row['neck_rad']}
    return pose, tick, provenance


def metrics(diff, samples, ticks):
    active = np.abs(diff) > FLOOR_MV
    return {eye: {'changed_receptors': int((np.abs(diff[:, mask]) > FLOOR_MV).any(axis=0).sum()),
                  'first_tick_above_floor': next((int(tick) for tick in ticks[active[:, mask].any(axis=1)]), None),
                  'peak_abs_mv': float(np.abs(diff[:, mask]).max()),
                  'rms_mv': float(np.sqrt(np.mean(diff[:, mask] ** 2)))}
            for eye, mask in samples.items()}


def run(args):
    reference = json.loads(read_bytes(args.projector_reference, T5_PARENT_SHA))['projector']
    archived = archived_gaze(args, reference)
    vision = FlightVision.from_files(args.receptor_table, args.body_ids)
    if vision.identity != reference['vision_identity']:
        raise ValueError('the physical rehearsal must use the pinned stock projector')
    actor = _cockpit(args.body, args.assets, True, True)
    legacy, _, settled = fly_prefix(actor, np.load(args.body_ids, allow_pickle=False))
    body = actor.observe()
    if body.tick != settled.body.tick:
        raise RuntimeError('the recorded eyes must use the measured settled pose')
    pose = (body.left_eye, body.right_eye)
    pose_tick = body.tick
    if archived is not None:
        pose, pose_tick, provenance = archived
        preparation = provenance['neck_preparation']
        if (preparation['model_identity'] != settled.body.model_identity
                or preparation['start_tick'] != settled.body.tick):
            raise ValueError('archived gaze came from a different cockpit or preparation tick')
    optics = legacy.optics
    bench = PitchBench(0.)
    neutral = bench.state()
    ticks = np.arange(EXPOSURES, dtype=np.int64) * HOLD
    fraction = np.clip((ticks - BASELINE_TICKS) / RAMP_TICKS, 0., 1.)
    angles = SIGN[:, None] * ANGLE_DEG * fraction
    omega = SIGN[:, None] * (ANGLE_DEG / (RAMP_TICKS * DT_MS / 1000.)) * (
        (ticks >= BASELINE_TICKS) & (ticks < BASELINE_TICKS + RAMP_TICKS))
    # Keep gauge input shared during the common prefix.
    omega[:, ticks <= BASELINE_TICKS] = 0.
    eyes = []
    for arm, speed in zip(angles, omega, strict=True):
        exposures = []
        for tick, deg, deg_s in zip(ticks, arm, speed, strict=True):
            bench.tick = int(tick * DT_MS / (1000. * bench.dt))
            bench.pitch_rad = math.radians(deg)
            bench.velocity = math.radians(deg_s)
            craft = replace(bench.state(), foot_clearance=neutral.foot_clearance)
            exposures.append(render(optics, craft, pose, int(tick)))
        eyes.append(exposures)
    rgb = np.array([[(frame.left_rgb, frame.right_rgb) for frame in arm] for arm in eyes])
    projector = AdaptedFlightVision(vision, eyes[0][0], baseline_scope='common 0 degree stock cabin',
                                    contrast_gain=reference['contrast_gain'])
    drive = np.stack([[projector.project(frame)[1] for frame in arm] for arm in eyes])
    first_possible = int(np.searchsorted(ticks, BASELINE_TICKS, side='right'))
    if any(not same_bytes(arm[:first_possible], rgb[0, :first_possible]) for arm in rgb[1:]):
        raise RuntimeError('the stock RGB changed before the mirrored physical pitch cues')
    if not same_bytes(drive[0], np.zeros_like(drive[0])):
        raise RuntimeError('the neutral fixed-gaze arm drifted')
    phases = {'moving': (ticks > BASELINE_TICKS) & (ticks < BASELINE_TICKS + RAMP_TICKS),
              'held': ticks >= BASELINE_TICKS + RAMP_TICKS}
    by_eye = {'left': vision._left, 'right': vision._right}
    pairs = {'positive': (1, 0), 'negative': (2, 0), 'positive_minus_negative': (1, 2)}
    measured = {label: {phase: metrics(drive[a, mask] - drive[b, mask], by_eye, ticks[mask])
                        for phase, mask in phases.items()} for label, (a, b) in pairs.items()}
    if archived is not None:
        if not np.isfinite(rgb).all() or not np.isfinite(drive).all():
            raise ValueError('archived gaze produced non-finite optical input')
        if any(not contrast['moving'][eye]['changed_receptors']
               for contrast in measured.values() for eye in by_eye):
            raise ValueError('archived gaze produced insufficient moving contrast in one or both eyes')
    args.output.mkdir(exist_ok=False, parents=True)
    trace = args.output / 'frames.npz'
    np.savez_compressed(trace, bodies=vision.body_ids, exposure_ticks=ticks, angle_deg=angles,
                        angular_speed_deg_s=omega, rgb=rgb, projected_mv=drive)
    result = {'schema': 'mukha.binocular-stock-pitch-excursion.v1', 'arms': NAMES, 'dt_ms': DT_MS,
              'hold_ticks': HOLD, 'baseline_ticks': BASELINE_TICKS, 'ramp_ticks': RAMP_TICKS,
              'angle_deg': ANGLE_DEG, 'first_possible_changed_exposure': first_possible,
              'mujoco': mujoco.__version__, 'camera_pose_body_tick': pose_tick,
              'camera_origin_mm': [eye.position_mm for eye in pose],
              'camera_rotation': [eye.rotation for eye in pose], 'projector': projector.metadata(),
              'classification': 'prescribed attitude stimulus with stock RGB and fixed measured gaze',
              'optical_metrics': measured, 'trace_sha256': digest(trace)}
    if archived is not None:
        result['camera_pose_source'] = provenance
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps(measured, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'assets', 'body-ids', 'receptor-table', 'projector-reference', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--gaze-result', type=Path, help='pinned binocular gaze-envelope JSON')
    cli.add_argument('--gaze-result-sha256', help='independently expected SHA-256 of the gaze-envelope JSON')
    cli.add_argument('--gaze', help='name of the reached gaze to replay')
    run(cli.parse_args())
