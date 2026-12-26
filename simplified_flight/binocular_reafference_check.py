"""Read both real eyes after a prescribed, contact-mediated pitch correction."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import DT_S
from .diagnostic import rotation
from .embodied import EmbodiedFlight, EyeFrame
from .flight_vision import FlightVision, _pinned_bytes
from .optics import CockpitOptics
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision
from .resident_pilot import EXTENSOR_BODIES, MOTOR_BODIES, ResidentPilot
from .right_pitch_pulse_check import PREFIX_MS, STICK_PAIRS, SilentProjection
from .right_pitch_train_check import DRIVE_MS, ONSET_DELAY_MS, QUIET_MS, SPACING_MS, PrescribedTrain, _cockpit


TILT_DEG, TARGET, FLOOR_MV = 12., (5., 3.), 1e-8
T5_PARENT_SHA = '4358754d0bff749d1f8052787297769946312d984259d8971550df79cd820570'
FIELDS = ('applied_tick', 'next_body_tick', 'pitch_command', 'pitch_rad', 'pitch_rate_rad_s',
          'next_lever_rad', 'next_front_contact_count', 'next_back_contact_count')


class WindowBlocked(CockpitOptics):
    @staticmethod
    def _outside(craft, craft_rotation, origin_mm, rays, target_xy):
        return np.zeros_like(rays)


def first(mask, ticks):
    selected = ticks[np.asarray(mask, dtype=bool)]
    return int(selected[0]) if selected.size else None


def fly_prefix(actor, ids):
    circuit = PrescribedTrain()
    pilot = ResidentPilot(circuit, ids, SilentProjection())
    flight = EmbodiedFlight(PitchBench(math.radians(TILT_DEG)), actor, pilot, TARGET)
    prep = round((PREFIX_MS + ONSET_DELAY_MS) / (DT_S * 1000.))
    for _ in range(prep // flight.neural_ticks):
        flight.advance()
    if actor.observe().tick != prep:
        raise RuntimeError('physical preparation did not reach the pulse boundary')
    return flight, circuit, flight.checkpoint()


def record(flight, circuit, snapshot, events):
    flight.restore(snapshot)
    circuit.events = dict.fromkeys(events, MOTOR_BODIES.index(EXTENSOR_BODIES[0]))
    history, exposures, contacts = [], [], {}

    def capture(plant, cockpit, eyes):
        body = cockpit.observe()
        exposures.append((plant.state(), (body.left_eye, body.right_eye), eyes))

    def contact(body):
        for pair in body.step_contacts:
            if pair.count and pair.name in STICK_PAIRS:
                contacts.setdefault(pair.name, body.tick)

    for _ in range(round((DRIVE_MS + QUIET_MS) / (flight.plant.dt * 1000.))):
        before = flight.cockpit.observe()
        craft, after = flight.advance(capture=capture, observe_body_step=contact)
        if craft.applied[1] != before.controls.pitch or after.tick != before.tick + flight.neural_ticks:
            raise RuntimeError('plant command and sampled passive lever or body clock differ')
        counts = {pair.name: pair.count for pair in after.contacts}
        history.append((before.tick, after.tick, craft.applied[1], flight.plant.pitch_rad,
                        craft.angular_velocity[1], after.stick_rad[1], *(counts[name] for name in STICK_PAIRS)))
    if circuit.emitted != events:
        raise RuntimeError('motor command schedule was not replayed exactly')
    return {'mechanics': np.asarray(history), 'exposures': exposures, 'contacts': contacts}


def render(optics, craft, poses, tick):
    transform = rotation(craft.quaternion)
    return EyeFrame(tick, *(optics.frame(craft=craft, craft_rotation=transform, target_xy=TARGET,
                                         eye_origin_mm=eye.position_mm, eye_rotation=eye.rotation) for eye in poses))


def pair_array(exposures):
    return np.stack([(exposure[2].left_rgb, exposure[2].right_rgb) for exposure in exposures])


def metrics(delta, ticks, columns):
    active = np.abs(delta[:, columns]) > FLOOR_MV
    return {'first_tick': first(active.any(axis=1), ticks),
            'responding_receptors': int(active.any(axis=0).sum()),
            'peak_abs_mv_per_tick': float(np.max(np.abs(delta[:, columns])))}


def optical_contrast(active, sham, center, vision, gain, *, side_attitude_panel):
    optics = CockpitOptics(center, side_attitude_panel=side_attitude_panel)
    blocked = WindowBlocked(center, side_attitude_panel=side_attitude_panel)
    baseline = active['exposures'][0][2] if not side_attitude_panel else render(
        optics, *active['exposures'][0][:2], active['exposures'][0][2].tick)
    adapted = AdaptedFlightVision(vision, baseline, baseline_scope='matched settled pitch episode',
                                  contrast_gain=gain)
    ticks, raw, fixed, cabin, observed = [], [], [], [], []
    for (craft, poses, eyes), (ref_craft, ref_poses, ref_eyes) in zip(
            active['exposures'], sham['exposures'], strict=True):
        if eyes.tick != ref_eyes.tick:
            raise RuntimeError('unmatched eye exposure clocks')
        tick = eyes.tick
        replay = render(optics, craft, poses, tick)
        live = replay if side_attitude_panel else eyes
        if not side_attitude_panel and (not np.array_equal(live.left_rgb, replay.left_rgb)
                                        or not np.array_equal(live.right_rgb, replay.right_rgb)):
            raise RuntimeError('offline comparison differs from actual stock optics at the same state')
        ref = render(optics, ref_craft, ref_poses, tick) if side_attitude_panel else ref_eyes
        held = render(optics, ref_craft, poses, tick)
        inward = render(blocked, craft, poses, tick)
        inward_held = render(blocked, ref_craft, poses, tick)
        for full, full_ref, inside, inside_ref in ((live.left_rgb, held.left_rgb, inward.left_rgb, inward_held.left_rgb),
                                                  (live.right_rgb, held.right_rgb, inward.right_rgb, inward_held.right_rgb)):
            interior_pixels = inside != inside_ref
            if not np.array_equal(full[interior_pixels], inside[interior_pixels]) or not np.array_equal(
                    full_ref[interior_pixels], inside_ref[interior_pixels]):
                raise RuntimeError('instrument contrast overlaps the exterior in same-pose images')
        project = adapted.project
        observed.append(project(live)[1] - project(ref)[1])
        fixed.append(project(live)[1] - project(held)[1])
        cabin.append(project(inward)[1] - project(inward_held)[1])
        raw.append((live.left_rgb, live.right_rgb, held.left_rgb, held.right_rgb))
        ticks.append(tick)
    ticks = np.asarray(ticks)
    observed, fixed, cabin = map(np.stack, (observed, fixed, cabin))
    contrast = {'live_minus_sham': observed, 'craft_only_same_pose': fixed,
                'cabin_only_same_pose': cabin, 'window_only_same_pose': fixed - cabin}
    summary = {name: {eye: metrics(delta, ticks, cols) for eye, cols in (
        ('left', vision._left), ('right', vision._right))} for name, delta in contrast.items()}
    return summary, {'exposure_ticks': ticks, 'active_and_fixed_craft_same_eye_rgb': np.stack(raw), **contrast}


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    reference = json.loads(_pinned_bytes(args.projector_reference, T5_PARENT_SHA))['projector']
    vision = FlightVision.from_files(args.receptor_table, args.body_ids)
    if vision.identity != reference['vision_identity']:
        raise ValueError('wrong projector for the native T5 evidence')
    ids = np.arange(-167216, 0, dtype=np.int64)
    ids[:len(MOTOR_BODIES)] = MOTOR_BODIES
    live = _cockpit(args.body, args.assets, True, True)
    cut = _cockpit(args.body, args.assets, False, True)
    operators = {name: fly_prefix(actor, ids) for name, actor in (('contact', live), ('cut', cut))}
    start = operators['contact'][2]
    cut_start = operators['cut'][2]
    if (start.body.integration_f64_le != cut_start.body.integration_f64_le or start.plant != cut_start.plant
            or start.body.tick != cut_start.body.tick or start.pilot != cut_start.pilot
            or start.effective_gravity_mm_s2 != cut_start.effective_gravity_mm_s2
            or not np.array_equal(operators['contact'][0].optics.center, operators['cut'][0].optics.center)
            or start.body.last_contact_counts != cut_start.body.last_contact_counts
            or any(start.body.last_contact_counts[1:])
            or any(a.tobytes() != b.tobytes() for a, b in zip(
                (start.eyes.left_rgb, start.eyes.right_rgb), (cut_start.eyes.left_rgb, cut_start.eyes.right_rgb),
                strict=True))):
        raise RuntimeError('contact intervention starts from different physical or optical state')
    pulse_tick = start.body.tick
    events = list(range(pulse_tick, pulse_tick + round(DRIVE_MS / (DT_S * 1000.)),
                        round(SPACING_MS / (DT_S * 1000.))))
    print(f'common state at {pulse_tick}, {len(events)} prescribed motor events', flush=True)
    results, arrays = {}, {}
    for mode, (flight, circuit, snapshot) in operators.items():
        sham = record(flight, circuit, snapshot, [])
        active = record(flight, circuit, snapshot, events)
        a, b = active['mechanics'], sham['mechanics']
        command = first(np.abs(a[:, 2] - b[:, 2]) > 1e-9, a[:, 0])
        attitude = first(np.abs(a[:, 3] - b[:, 3]) > 1e-12, a[:, 1])
        report = {'active_contacts': active['contacts'], 'sham_contacts': sham['contacts'],
                  'first_changed_command_body_tick': command, 'first_changed_pitch_body_tick': attitude,
                  'final_active_pitch_deg': math.degrees(a[-1, 3]), 'final_sham_pitch_deg': math.degrees(b[-1, 3]),
                  'final_contact_effect_deg': math.degrees(a[-1, 3] - b[-1, 3]), 'optics': {}}
        for name, side in (('stock', False), ('stock_side_attitude', True)):
            report['optics'][name], payload = optical_contrast(active, sham, flight.optics.center, vision,
                                                               reference['contrast_gain'], side_attitude_panel=side)
            arrays.update({f'{mode}_{name}_{key}': value for key, value in payload.items()})
        arrays.update({f'{mode}_active_mechanics': a, f'{mode}_sham_mechanics': b,
                       f'{mode}_sham_stock_rgb': pair_array(sham['exposures'])})
        results[mode] = report
        print(json.dumps({mode: report}, allow_nan=False), flush=True)
    engaged, separated = results['contact'], results['cut']
    if (not engaged['active_contacts'] or engaged['first_changed_command_body_tick'] is None
            or engaged['first_changed_pitch_body_tick'] is None or separated['active_contacts']
            or separated['sham_contacts'] or separated['first_changed_command_body_tick'] is not None
            or separated['first_changed_pitch_body_tick'] is not None
            or any(separated['optics'][name]['craft_only_same_pose'][eye]['first_tick'] is not None
                   for name in separated['optics'] for eye in ('left', 'right'))):
        raise RuntimeError('mechanical comparator failed to isolate the contact')
    contact_tick = min(engaged['active_contacts'].values())
    changed_command = engaged['first_changed_command_body_tick']
    changed_attitude = engaged['first_changed_pitch_body_tick']
    if not contact_tick <= changed_command < changed_attitude:
        raise RuntimeError('contact, command, attitude violated causal order')
    for optical in engaged['optics'].values():
        for eye in ('left', 'right'):
            appearance = optical['craft_only_same_pose'][eye]['first_tick']
            if appearance is not None and appearance < changed_attitude:
                raise RuntimeError('optical craft effect precedes the measured attitude change')
    args.output.mkdir()
    trace = args.output / 'traces.npz'
    np.savez_compressed(trace, bodies=vision.body_ids, motor_ticks=events, **arrays)
    with trace.open('rb') as stream:
        trace_sha = file_digest(stream, 'sha256').hexdigest()
    output = {'schema': 'mukha.binocular-contact-reafference.v1', 'mujoco': mujoco.__version__,
              'body_clock_ms': DT_S * 1000., 'mechanics_fields': FIELDS, 'tilt_deg': TILT_DEG,
              'induction': False, 'prescribed_motor_body': EXTENSOR_BODIES[0], 'motor_ticks': events,
              'common_integration_sha256': sha256(start.body.integration_f64_le).hexdigest(),
              'stock_vision_identity': vision.identity, 'assay_floor_mv_per_tick': FLOOR_MV,
              'trace_sha256': trace_sha, 'result': results}
    (args.output / 'result.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'assets', 'body-ids', 'receptor-table', 'projector-reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
