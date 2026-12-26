"""Render opposite prescribed cabin yaw angles at one mechanically settled gaze."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .binocular_pitch_excursion_capture import (
    ANGLE_DEG, BASELINE_TICKS, DT_MS, EXPOSURES, HOLD, NAMES, RAMP_TICKS, SIGN, metrics,
)
from .binocular_reafference_check import TARGET, T5_PARENT_SHA, WindowBlocked, fly_prefix, render
from .cockpit import DT_S
from .flight_vision import FlightVision
from .native_t5_check import read_bytes, same_bytes
from .optics import landing_pad_image_centroid
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision
from .right_pitch_train_check import _cockpit
from .vs_native_off_population import digest


SCHEMA = 'mukha.binocular-neck-yaw-optics.v2'
BASELINE = 'common upright zero-yaw cabin'
MOTION = {'zero': 'stationary', 'positive': 'pad moves right', 'negative': 'pad moves left'}


def schedule():
    ticks = np.arange(EXPOSURES, dtype=np.int64) * HOLD
    ratio = round(PitchBench.dt / DT_S)
    if (not np.isclose(DT_S * 1000, DT_MS, atol=1e-14, rtol=0.)
            or not np.isclose(ratio * DT_S, PitchBench.dt, atol=1e-14, rtol=0.)
            or np.any(ticks % ratio)):
        raise ValueError('camera exposures must coincide with vehicle and neural ticks')
    yaw = SIGN[:, None] * ANGLE_DEG * np.clip((ticks - BASELINE_TICKS) / RAMP_TICKS, 0., 1.)
    return ticks, ticks // ratio, yaw


def pad_displacement(rgb):
    """Measure the fixed ground landmark in the rendered panoramas, independently of the quaternion."""
    # Longitude and column increase toward cabin +Y (left). The window can
    # clip the outer ring, so measure the central disc for the sign decision.
    evidence = {}
    for i, side in enumerate(('left', 'right')):
        measurements = {}
        for name, arm in zip(NAMES, rgb, strict=True):
            image = arm[-1, i]
            ring = landing_pad_image_centroid(image)
            rows, cols = np.nonzero(np.all(np.abs(image - (.41, .33, .046)) < .003, axis=-1))
            if ring is None or not rows.size:
                raise ValueError(f'landing pad not visible to {side} eye in {name}')
            measurements[name] = {'disc_column': float(cols.mean()), 'disc_pixels': int(cols.size),
                                  'ring_column': ring[1], 'ring_pixels': ring[2]}
        origin = measurements['zero']['disc_column']
        for name, sign in zip(NAMES[1:], SIGN[1:], strict=True):
            shift = measurements[name]['disc_column'] - origin
            measurements[name]['shift_columns_toward_left'] = shift
            if sign * shift >= 0.:
                raise RuntimeError(f'{side} eye sees wrong direction for {name} cabin yaw: {shift}')
        evidence[side] = measurements
    return evidence


def run(args):
    parent = json.loads(read_bytes(args.projector_reference, T5_PARENT_SHA))
    reference = parent['projector']
    vision = FlightVision.from_files(args.receptor_table, args.body_ids)
    if parent['engineering_pass'] is not True or vision.identity != reference['vision_identity']:
        raise ValueError('the projector must match the pinned eye calibration')
    actor = _cockpit(args.body, args.assets, True, True)
    flight, _, settled = fly_prefix(actor, np.load(args.body_ids, allow_pickle=False))
    body = actor.observe()
    if body.tick != settled.body.tick:
        raise RuntimeError('the measured eye pose must match the common snapshot')
    eyes = body.left_eye, body.right_eye
    optics = flight.optics
    covered = WindowBlocked(optics.center)

    ticks, vehicle_ticks, yaw = schedule()
    stationary = PitchBench(0.).state()
    baseline_covered = render(covered, stationary, eyes, 0)
    arms = []
    for trajectory in yaw:
        frames = []
        for tick, step, angle in zip(ticks, vehicle_ticks, trajectory, strict=True):
            half = .5 * np.deg2rad(angle)
            quaternion = float(np.cos(half)), 0., 0., float(np.sin(half))
            # The stimulus has its own zero. The settled body tick labels the
            # fixed poses only. RocketState.tick counts 5-ms steps, EyeFrame.tick 0.1-ms steps.
            speed = (float(np.deg2rad(trajectory[-1]) / (RAMP_TICKS * DT_S))
                     if BASELINE_TICKS <= tick < BASELINE_TICKS + RAMP_TICKS else 0.)
            craft = replace(stationary, tick=int(step), time=int(step) * PitchBench.dt,
                            quaternion=quaternion, angular_velocity=(0., 0., speed))
            blocked = render(covered, craft, eyes, int(tick))
            if (not same_bytes(blocked.left_rgb, baseline_covered.left_rgb)
                    or not same_bytes(blocked.right_rgb, baseline_covered.right_rgb)):
                raise RuntimeError('a yaw-only contrast affected the instrument or cabin pixels')
            frames.append(render(optics, craft, eyes, int(tick)))
        arms.append(frames)

    projector = AdaptedFlightVision(vision, arms[0][0], baseline_scope=BASELINE,
                                    contrast_gain=reference['contrast_gain'])
    rgb = np.asarray([[(frame.left_rgb, frame.right_rgb) for frame in arm] for arm in arms])
    drive = np.asarray([[projector.project(frame)[1] for frame in arm] for arm in arms])
    if not (np.isfinite(rgb).all() and np.isfinite(drive).all() and not np.any(drive[0])):
        raise RuntimeError('the stationary optical control must be finite and zero after adaptation')
    fork = int(np.searchsorted(ticks, BASELINE_TICKS, side='right'))
    if any(not same_bytes(arm[:fork], rgb[0, :fork]) for arm in rgb[1:]):
        raise RuntimeError('the mirror arms must have a common RGB prefix')
    landmark = pad_displacement(rgb)
    moving = (ticks > BASELINE_TICKS) & (ticks < BASELINE_TICKS + RAMP_TICKS)
    by_eye = {'left': vision._left, 'right': vision._right}
    comparisons = {'positive_minus_zero': (1, 0), 'negative_minus_zero': (2, 0),
                   'positive_minus_negative': (1, 2)}
    measured = {name: metrics(drive[a, moving] - drive[b, moving], by_eye, ticks[moving])
                for name, (a, b) in comparisons.items()}
    resolvable = all(row['changed_receptors'] for contrast in measured.values() for row in contrast.values())

    args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output / 'frames.npz'
    np.savez_compressed(trace, bodies=vision.body_ids, exposure_ticks=ticks, yaw_deg=yaw,
                        vehicle_ticks=vehicle_ticks, time_s=vehicle_ticks * PitchBench.dt,
                        rgb=rgb, projected_mv=drive)
    result = {'schema': SCHEMA, 'arms': NAMES, 'graph_sha256': parent['graph_sha256'],
              'hold_ticks': HOLD, 'dt_ms': DT_MS, 'baseline_ticks': BASELINE_TICKS,
              'ramp_ticks': RAMP_TICKS, 'angle_deg': ANGLE_DEG, 'common_exposures': fork,
              'eye_pose_tick': body.tick, 'blocked_window_frames_equal': True,
              'vehicle_dt_s': PitchBench.dt, 'camera_origin_mm': [eye.position_mm for eye in eyes],
              'camera_rotation': [eye.rotation for eye in eyes], 'optical_center_mm': optics.center.tolist(),
              'cockpit_model_identity': settled.body.model_identity, 'fixed_neck_rad': body.neck_rad,
              'target_xy_m': TARGET, 'positive_yaw': 'cabin +X rotates toward +Y (left) about world +Z',
              'motion_in_eye': MOTION, 'landing_pad_held': landmark,
              'projector': projector.metadata(), 'moving_contrasts': measured,
              'trace_sha256': digest(trace), 'bilateral_optical_contrast': resolvable,
              'scope': 'Prescribed cabin yaw at fixed measured gaze. Provisional receptor axes. No head movement.'}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'bilateral_optical_contrast': resolvable, 'moving_contrasts': measured}, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'assets', 'body-ids', 'receptor-table', 'projector-reference', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
