"""Read a physical pitch instrument through the standard held eye-frame path."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, DT_S
from .diagnostic import rotation
from .embodied import EmbodiedFlight
from .flight_vision import _EyeSampler
from .optics import CockpitOptics
from .pitch_bench import PitchBench
from .plant import GRAVITY, _controls
from .vs_cockpit_pose_check import NeutralPilot, TARGET_XY


ANGLES = (-18, -9, 0, 9, 18)
OFFSETS_DEG = (-2, 0, 2)
HOLD_MS = (120, 240)
OPPONENT_SIGN = {231360: 1, 192346: -1}


class FixedIndex(CockpitOptics):
    def _side_attitude(self, out, origin, rays, front_hits, front_distance, pitch_rad, pitch_rate_rad_s):
        super()._side_attitude(out, origin, rays, front_hits, front_distance, 0.0, pitch_rate_rad_s)


class HeldAngle(PitchBench):
    def step(self, throttle, pitch, yaw, roll):
        self.applied = _controls(throttle, pitch, yaw, roll)
        self.tick += 1
        return self.state()


class FrameReceiver(NeutralPilot):
    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        self.eyes = eyes
        return super().advance_held(tick, eyes, temperature_c, ticks, induction=induction)

    def checkpoint(self):
        return None

    def restore(self, state):
        if state is not None:
            raise ValueError("unexpected state for frame receiver")


def run(body, assets, registration):
    data = json.loads(registration)
    if data['scope'] != 'geometric_candidate_screen_cross_specimen_not_neural_input':
        raise ValueError('expected the two-column candidate screen')
    offsets = np.array([(a, e) for a in OFFSETS_DEG for e in OFFSETS_DEG])
    candidates = {}
    for row in data['results']:
        candidates[row['r8y']] = {
            r['right_lens_author_row']: np.array([r['azimuth_deg'], r['elevation_deg']]) + offsets
            for r in row['candidate_rays']
        }
    if set(candidates) != set(OPPONENT_SIGN) or not all(candidates.values()):
        raise ValueError('expected both R8y columns')
    keys = [(body_id, lens) for body_id, rays in candidates.items() for lens in rays]
    ray_bank = np.vstack([candidates[body_id][lens] for body_id, lens in keys])
    shape = (96, 192, 3)
    sampler = _EyeSampler(ray_bank, shape)
    samplers_per_candidate = len(offsets)

    def make_flight(angle, enabled):
        actor = Cockpit(body, asset_manifest=assets, rest_gravity_mm_s2=-1000 * GRAVITY,
                        right_knee_actuation=True, neck_reference_support=True)
        return EmbodiedFlight(HeldAngle(math.radians(angle)), actor, FrameReceiver(), TARGET_XY,
                              side_attitude_panel=enabled)

    captures, frames, replay = {}, {}, None
    for angle in ANGLES:
        flight = make_flight(angle, True)
        if flight.eyes.right_rgb.shape != shape:
            raise AssertionError('unexpected camera resolution')
        stationary = FixedIndex(flight.optics.center, side_attitude_panel=True)
        unmodified = CockpitOptics(flight.optics.center)
        samples = []
        while flight.cockpit.observe().tick < round(HOLD_MS[1] / (DT_S * 1000)):
            def capture(plant, actor, eyes):
                craft, eye = plant.state(), actor.observe().right_eye
                time_ms = round(eyes.tick * DT_S * 1000)
                if time_ms < HOLD_MS[0]:
                    return
                if not math.isclose(plant.pitch_rad, math.radians(angle), rel_tol=0, abs_tol=1e-10):
                    raise AssertionError('fixture drifted from its declared held angle')
                view = dict(craft=craft, craft_rotation=rotation(craft.quaternion), target_xy=TARGET_XY,
                            eye_origin_mm=eye.position_mm, eye_rotation=eye.rotation)
                changed = eyes.right_rgb
                controls = unmodified.frame(**view), stationary.frame(**view)
                samples.append((eyes, *(sampler.sample(im) for im in (changed, *controls))))
                if time_ms == 200:
                    frames[f'angle_{angle:+d}'] = changed

            flight.advance(capture=capture)
            if samples and flight.eyes is samples[-1][0] and flight.pilot.eyes is not flight.eyes:
                raise AssertionError('pilot did not receive the measured frame')
        if [row[0].tick for row in samples] != list(range(1200, 2400, 200)):
            raise AssertionError('held exposure times did not match')
        captures[angle] = np.array([row[1:] for row in samples])

        if angle == 9:
            saved = flight.checkpoint()
            child = make_flight(angle, True)
            child.restore(saved)
            flight.advance()
            child.advance()
            replay = all(getattr(flight.eyes, field).tobytes() == getattr(child.eyes, field).tobytes()
                         for field in ('left_rgb', 'right_rgb')) and flight.eyes.tick == child.eyes.tick
            if not replay:
                raise AssertionError('restored exposure differs')
            wrong_layout = make_flight(angle, False)
            try:
                wrong_layout.restore(saved)
            except ValueError as exc:
                if 'instrument layout' not in str(exc) or wrong_layout.cockpit.observe().tick != 0:
                    raise
            else:
                raise AssertionError('wrong instrument layout accepted saved state')

    verdicts = []
    for i, (body_id, lens) in enumerate(keys):
        select = slice(i * samplers_per_candidate, (i + 1) * samplers_per_candidate)
        delta = {angle: (values - captures[0])[:, :, select] for angle, values in captures.items()}
        rows = {}
        for angle, values in delta.items():
            if angle:
                signed = OPPONENT_SIGN[body_id] * np.sign(angle) * values[:, 0]
                rows[str(angle)] = {'signed_contrast_min': float(signed.min()),
                                    'signed_contrast_max': float(signed.max()),
                                    'covered_max_abs': float(abs(values[:, 1]).max()),
                                    'fixed_index_max_abs': float(abs(values[:, 2]).max())}
        verdicts.append({'body_id': body_id, 'lens_row': lens, 'by_angle': rows})
    minimum = min(row['signed_contrast_min'] for lens in verdicts for row in lens['by_angle'].values())
    covered = max(row['covered_max_abs'] for lens in verdicts for row in lens['by_angle'].values())
    fixed = max(row['fixed_index_max_abs'] for lens in verdicts for row in lens['by_angle'].values())
    metrics = {'minimum_signed_delta': minimum, 'max_panel_absent_delta': covered,
               'max_fixed_index_delta': fixed, 'passes': bool(minimum >= .012 and minimum > fixed + .004
                                                             and covered <= .001)}
    return {'scope': 'physical panel pixels through EmbodiedFlight, neutral motor commands',
            'registration_sha256': sha256(registration).hexdigest(), 'body_identity': flight.checkpoint().body.model_identity,
            'angles_deg': ANGLES, 'azimuth_and_elevation_offsets_deg': OFFSETS_DEG, 'hold_ms': HOLD_MS,
            'sample_count_per_angle': len(captures[0]), 'layout_restore_exact': replay,
            'optical_gate': metrics, 'per_candidate': verdicts}, frames


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'assets', 'registration', 'output', 'frames'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result, frames = run(args.body, args.assets, args.registration.read_bytes())
    with args.frames.open('xb') as out:
        np.savez_compressed(out, **frames)
    result['frames_sha256'] = sha256(args.frames.read_bytes()).hexdigest()
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(result['optical_gate']))
