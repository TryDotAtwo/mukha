"""Check visible held-angle changes at an anatomically assigned retinal column."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit
from .diagnostic import rotation
from .flight_vision import _EyeSampler
from .optics import CockpitOptics
from .plant import GRAVITY
from .vs_cockpit_pose_check import PitchRamp, TARGET_XY
from .vs_population_check import SHAPE, projection


COLUMN_SHA = 'aceb35ea500d993cd3ef22b7efbb4724a2f7913d41ace2c3add2a7e396832967'
R8_BODIES = (231360, 192346)


def check(args):
    pose_bytes = args.poses.read_bytes()
    poses = json.loads(pose_bytes)
    if (poses['schema'] != 'mukha.vs-cockpit-pose-check.v1' or poses['mujoco'] != mujoco.__version__
            or poses['body_source_sha256'] != sha256(args.body.read_bytes()).hexdigest()
            or poses['body_asset_manifest_sha256'] != sha256(args.assets.read_bytes()).hexdigest()):
        raise ValueError('incompatible pose, body or asset inputs')
    columns = args.columns.read_bytes()
    if sha256(columns).hexdigest() != COLUMN_SHA:
        raise ValueError('unrecognized author-derived column assignment')
    match = {int(row['body_id']): row for row in csv.DictReader(columns.decode().splitlines())
             if int(row['body_id']) in R8_BODIES and row['side'] == 'R' and row['source_cell_type'] == 'R8y'}
    retina = projection(args.retina, args.body_ids)
    indices = {tuple(h): i for i, h in enumerate(retina['right_hexes'])}
    routes = {}
    for body in R8_BODIES:
        row = match[body]
        column = (int(row['hex1']), int(row['hex2']))
        i = indices.get(column)
        routes[str(body)] = {'right_hex': column, 'model_ray_deg': None if i is None else retina['rays_deg'][i]}
    enrolled = {body: row['model_ray_deg'] for body, row in routes.items() if row['model_ray_deg'] is not None}
    if set(enrolled) != {'231360'}:
        raise ValueError('the fixed camera enrollment changed')

    neck_support = poses.get('neck_reference_support', False)
    if type(neck_support) is not bool:
        raise ValueError('invalid neck profile in recorded poses')
    cockpit = Cockpit(args.body, asset_manifest=args.assets, rest_gravity_mm_s2=-1000 * GRAVITY,
                      right_knee_actuation=True, neck_reference_support=neck_support)
    if neck_support and cockpit.model_identity != poses['cockpit_model_identity']:
        raise ValueError('camera replay has a different supported cabin identity')
    body = cockpit.observe()
    optics = CockpitOptics(np.mean([body.left_eye.position_mm, body.right_eye.position_mm], axis=0))
    sampler = _EyeSampler(np.asarray(list(enrolled.values())), SHAPE)
    registration_path = getattr(args, 'registration', None)
    candidate_samplers = {}
    registration_bytes = None
    if registration_path is not None:
        registration_bytes = registration_path.read_bytes()
        registration = json.loads(registration_bytes)
        if registration['scope'] != 'geometric_candidate_screen_cross_specimen_not_neural_input':
            raise ValueError('expected a geometric candidate screen')
        for row in registration['results']:
            body_id = str(row['r8y'])
            if row['column'] != list(routes[body_id]['right_hex']) or body_id in candidate_samplers:
                raise ValueError('registration and camera column assignments differ')
            lens_ids = [candidate['right_lens_author_row'] for candidate in row['candidate_rays']]
            angles = [(candidate['azimuth_deg'], candidate['elevation_deg']) for candidate in row['candidate_rays']]
            candidate_samplers[body_id] = (lens_ids, _EyeSampler(np.asarray(angles), SHAPE))
        if set(candidate_samplers) != set(routes):
            raise ValueError('missing registration candidate columns')
    bench = PitchRamp(0.)
    observed = {}
    first, last = poses['window_ms']['late_hold']
    for case in ('held', 'up', 'down'):
        observations = []
        for row in poses['exposures'][case]:
            if not first <= row['time_ms'] < last:
                continue
            bench.pitch_rad = math.radians(row['pitch_deg_about_plus_y'])
            craft = bench.state()
            image = optics.frame(craft=craft, craft_rotation=rotation(craft.quaternion), target_xy=TARGET_XY,
                                 eye_origin_mm=row['right_eye_origin_mm'], eye_rotation=row['right_eye_rotation'])
            if sha256(image).hexdigest() != row['right_rgb_sha256']:
                raise ValueError(f'could not reproduce captured RGB: {case} at {row["time_ms"]} ms')
            observation = {'time_ms': row['time_ms'], 'pitch_deg': row['pitch_deg_about_plus_y'],
                           'luminance_at_enrolled_rays': dict(zip(enrolled, sampler.sample(image).tolist()))}
            if candidate_samplers:
                observation['luminance_at_candidate_rays'] = {
                    body_id: dict(zip(lens_ids, candidate.sample(image).tolist()))
                    for body_id, (lens_ids, candidate) in candidate_samplers.items()
                }
            observations.append(observation)
        if len(observations) != (last - first) // poses['exposure_ms']:
            raise ValueError('incomplete held exposure window')
        observed[case] = observations
    lon = np.degrees(np.arctan2(optics.rays[..., 1], optics.rays[..., 0]))
    lat = np.degrees(np.arcsin(optics.rays[..., 2]))
    azimuth, elevation = enrolled['231360']
    spot_values = {}
    for offset in (-7.5, 0., 7.5):
        pixels = (abs(lon - azimuth) <= 3.75) & (abs(lat - elevation - offset) <= 3.75)
        image = np.repeat(pixels[..., None], 3, axis=2).astype(np.float32)
        spot_values[str(offset)] = float(sampler.sample(image)[0])
    if spot_values['0.0'] <= max(spot_values['-7.5'], spot_values['7.5']) + .5:
        raise AssertionError('the stationary spot lacks a discriminating optical positive control')
    result = {'schema': 'mukha.cockpit-r8-visibility.v1', 'scope': 'luminance sampling only; no neuronal drive',
              'pose_result_sha256': sha256(pose_bytes).hexdigest(), 'assignment_sha256': COLUMN_SHA,
              'column_assignments': routes, 'single_ray_spot_control_luminance': spot_values,
              'late_hold_camera_frames': observed, 'verified_frame_count': sum(map(len, observed.values()))}
    if registration_bytes is not None:
        result['candidate_registration_sha256'] = sha256(registration_bytes).hexdigest()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('poses', 'body', 'assets', 'columns', 'retina', 'body-ids', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--registration', type=Path)
    args = parser.parse_args()
    result = check(args)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
