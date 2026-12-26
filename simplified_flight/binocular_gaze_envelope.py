"""Screen mechanically reached gazes on the unmasked stock cockpit."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .binocular_native_replay import FLOOR_MV, HOLD
from .binocular_pitch_excursion_capture import ANGLE_DEG
from .binocular_reafference_check import T5_PARENT_SHA, WindowBlocked, fly_prefix, render
from .cockpit import DT_S, MotorActivation
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_t5_check import read_bytes, same_bytes
from .neck_mechanics_check import DURATION_TICKS
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision
from .right_pitch_train_check import _cockpit
from .vs_native_off_population import digest


COMMANDS = {
    'neutral': MotorActivation(),
    'yaw_left': MotorActivation(neck_yaw=1.),
    'yaw_right': MotorActivation(neck_yaw=-1.),
    'pitch_up': MotorActivation(neck_pitch=-1.),
    'pitch_down': MotorActivation(neck_pitch=1.),
}


def reached_gazes(actor, checkpoint, gravity):
    for name, command in COMMANDS.items():
        actor.restore(checkpoint)
        for _ in range(DURATION_TICKS):
            state = actor.step(command, effective_gravity_mm_s2=gravity)
        if state.tick != checkpoint.tick + DURATION_TICKS:
            raise RuntimeError('the physical neck preparation skipped a tick')
        yield name, command, state


def panel_component(zero, full, blocked_zero, blocked_full):
    """Replay the actual stock panel pixels over the unchanged reference scene."""
    images = []
    for rest, posed, rest_blocked, posed_blocked in zip(
        (zero.left_rgb, zero.right_rgb), (full.left_rgb, full.right_rgb),
        (blocked_zero.left_rgb, blocked_zero.right_rgb),
        (blocked_full.left_rgb, blocked_full.right_rgb), strict=True,
    ):
        panel = np.any(posed_blocked != rest_blocked, axis=-1)
        if not (same_bytes(rest[panel], rest_blocked[panel])
                and same_bytes(posed[panel], posed_blocked[panel])):
            raise RuntimeError('the window control changed the stock panel pixels')
        images.append(np.where(panel[..., None], posed, rest))
    return EyeFrame(full.tick, *images)


def contrast_metrics(full, panel):
    def magnitude(values):
        absolute = np.abs(values)
        changed = absolute > FLOOR_MV
        return {'changed_receptors': int(changed.sum()), 'sum_abs_mv': float(absolute[changed].sum())}

    total, inside, outside = map(magnitude, (full, panel, full - panel))
    return {'full': total, 'panel': inside, 'exterior': outside,
            'exterior_over_panel': (outside['sum_abs_mv'] / inside['sum_abs_mv']
                                    if inside['changed_receptors'] else None)}


def evaluate_gaze(vision, gain, optics, blocked, pose):
    bench = PitchBench(0.)
    neutral = bench.state()
    zero = render(optics, neutral, pose, 0)
    blocked_zero = render(blocked, neutral, pose, 0)
    projector = AdaptedFlightVision(vision, zero, baseline_scope='stock zero pitch at this fixed gaze',
                                    contrast_gain=gain)
    eyes = {'left': vision._left, 'right': vision._right}
    signs, full_by_sign = {}, {}
    for name, degrees in (('positive', ANGLE_DEG), ('negative', -ANGLE_DEG)):
        bench.tick = round(HOLD * DT_S / bench.dt)
        bench.pitch_rad = math.radians(degrees)
        craft = replace(bench.state(), foot_clearance=neutral.foot_clearance)
        full = render(optics, craft, pose, HOLD)
        blocked_full = render(blocked, craft, pose, HOLD)
        panel = panel_component(zero, full, blocked_zero, blocked_full)
        full_drive = projector.project(full)[1]
        panel_drive = projector.project(panel)[1]
        signs[name] = {eye: contrast_metrics(full_drive[mask], panel_drive[mask]) for eye, mask in eyes.items()}
        full_by_sign[name] = full_drive
    difference = full_by_sign['positive'] - full_by_sign['negative']
    differs = {eye: int(np.count_nonzero(np.abs(difference[mask]) > FLOOR_MV)) for eye, mask in eyes.items()}
    return signs, differs


def worst_ratio(signs, eye):
    ratios = [values[eye]['exterior_over_panel'] for values in signs.values()]
    return None if None in ratios else max(ratios)


def measured_reference(receipt):
    rows = receipt['supported_signed_commands']
    result = {}
    for axis, name in enumerate(('neck_yaw', 'neck_pitch')):
        for sign in (-1, 1):
            key = f'{name}:{sign:+}'
            terminal = rows[key]['drive']['terminal_rad']
            if len(terminal) != 2 or not all(math.isfinite(value) for value in terminal) or sign * terminal[axis] <= 0:
                raise ValueError(f'neck reference has no supported signed displacement for {key}')
            result[key] = terminal
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    neck = json.loads(args.neck_receipt.read_bytes())
    measured_neck = measured_reference(neck)
    reference = json.loads(read_bytes(args.projector_reference, T5_PARENT_SHA))['projector']
    vision = FlightVision.from_files(args.receptor_table, args.body_ids)
    if vision.identity != reference['vision_identity']:
        raise ValueError('the gaze screen must use the pinned stock projector')
    actor = _cockpit(args.body, args.assets, True, True)
    flight, _, settled = fly_prefix(actor, np.load(args.body_ids, allow_pickle=False))
    start = actor.observe()
    gravity = settled.effective_gravity_mm_s2
    blocked = WindowBlocked(flight.optics.center)
    results = {}
    for name, command, state in reached_gazes(actor, settled.body, gravity):
        pose = (state.left_eye, state.right_eye)
        signs, differs = evaluate_gaze(vision, reference['contrast_gain'], flight.optics, blocked, pose)
        results[name] = {'command': [command.neck_yaw, command.neck_pitch], 'body_tick': state.tick,
                         'neck_rad': state.neck_rad, 'camera_origin_mm': [eye.position_mm for eye in pose],
                         'camera_rotation': [eye.rotation for eye in pose], 'optical_metrics': signs,
                         'positive_minus_negative_changed_receptors': differs,
                         'worst_ratio_by_eye': {eye: worst_ratio(signs, eye) for eye in ('left', 'right')}}

    ratios = {name: row['worst_ratio_by_eye']['right'] for name, row in results.items()}
    finite = {name: ratio for name, ratio in ratios.items() if ratio is not None}
    best = min(finite, key=finite.__getitem__) if finite else None
    neutral = ratios['neutral']
    improves = best is not None and best != 'neutral' and (neutral is None or finite[best] < neutral)
    report = {
        'schema': 'mukha.binocular-gaze-envelope.v1',
        'scope': 'static optical geometry from mechanically prepared gazes; no neural or gaze-control result',
        'objective': 'minimize max over both pitch signs of exterior/panel absolute projected input in the right eye',
        'roi': 'all pinned R1-R6 of each eye; each receptor has one sum term after stock bilinear sampling',
        'panel_attribution': 'unmasked stock frame is scored; window-blocked rendering attributes changed panel pixels',
        'input_floor_mv': FLOOR_MV,
        'pitch_deg': [0., ANGLE_DEG, -ANGLE_DEG],
        'projector': {'vision_identity': vision.identity, 'contrast_gain': reference['contrast_gain'],
                      'baseline': 'zero pitch at each common frozen gaze'},
        'neck_preparation': {'source': 'neck_mechanics_check.py signed 120 ms command protocol',
                             'mujoco': mujoco.__version__, 'start_tick': settled.body.tick,
                             'pulse_ticks': DURATION_TICKS, 'model_identity': settled.body.model_identity,
                             'effective_gravity_mm_s2': gravity, 'start_neck_rad': start.neck_rad,
                             'reference_sha256': digest(args.neck_receipt),
                             'reference_model_identity': neck['supported_model_identity'],
                             'reference_terminal_rad': measured_neck},
        'best_gaze': best,
        'improves_on_neutral': improves,
        'best_panel_dominates_both_signs': best is not None and finite[best] < 1.,
        'gazes': results,
    }
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'best_gaze': best, 'worst_right_ratios': ratios}, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'assets', 'body-ids', 'receptor-table', 'projector-reference', 'neck-receipt', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
