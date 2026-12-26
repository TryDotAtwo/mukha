"""Check two equal-photon side-panel stimuli through the ordinary eye-frame path."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cockpit import Cockpit, MotorActivation
from .embodied import EmbodiedFlight
from .flight_vision import _EyeSampler
from .lesson_runtime import physical_start_sha256
from .optics import SPECTRAL_BANDS_NM, SpectralSpot
from .pitch_bench import PitchBench
from .plant import GRAVITY


REGISTRATION = '1dc96d18adf30f5dbc90b5acaaa84a6f1dac61455aa62ecae87c23e60ea0ce08'
LENS_ROWS = (695, 540)
R7_CANDIDATES = (199908, 208565)
TARGET_XY = (5., 3.)
PULSE_TICKS = (200, 600)


class Receiver:
    """Hold the most recently delivered exposure without driving any muscles."""

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        self.eyes = eyes
        return (MotorActivation(),) * ticks

    def checkpoint(self):
        return SimpleNamespace(activation=(0., 0.), left_extensor_activation=None, thermal=None)

    def restore(self, state):
        self.eyes = None


def flux_at_rays(frame, sampler):
    bands = frame.right_spectral[sampler.rows, sampler.columns]
    return (bands * sampler.weights[:, :, None]).sum(axis=1)


def choose_spot(flight, row):
    eye = flight.cockpit.observe().right_eye
    origin = np.asarray(eye.position_mm) - flight.optics.center
    ray = np.asarray(row['ray_forward_left_up']) @ np.asarray(eye.rotation).reshape(3, 3).T
    forward, front_distance = flight.optics.front_intersection(origin, ray[None])
    visible, distance = flight.optics.side_attitude_intersection(origin, ray[None], forward, front_distance)
    if not visible[0]:
        raise AssertionError('the selected candidate ray does not reach the physical side instrument')
    point = (origin + distance[0] * ray)[[0, 2]]
    x, z = flight.optics.SIDE_ATTITUDE_X, flight.optics.SIDE_ATTITUDE_Z
    rim = min(point[0] - x[0], x[1] - point[0], point[1] - z[0], z[1] - point[1])
    return tuple(map(float, point)), min(.14, .8 * float(rim))


def run(source, assets, registration_path, output):
    raw = registration_path.read_bytes()
    if sha256(raw).hexdigest() != REGISTRATION:
        raise ValueError('the candidate ray geometry changed')
    registration = json.loads(raw)
    rows = {row['right_lens_author_row']: row for receptor in registration['results']
            for row in receptor['candidate_rays'] if row['right_lens_author_row'] in LENS_ROWS}

    def make_flight(spot=None, *, start_tick=0):
        body = Cockpit(source, asset_manifest=assets, right_knee_actuation=True,
                        neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY)
        return EmbodiedFlight(PitchBench(0.), body, Receiver(), TARGET_XY, side_attitude_panel=True,
                              spectral_spot=spot, neural_start_tick=start_tick)

    plain = make_flight()
    center, radius = choose_spot(plain, rows[LENS_ROWS[0]])
    sampler = _EyeSampler(np.array([[rows[lens]['azimuth_deg'], rows[lens]['elevation_deg']]
                                    for lens in LENS_ROWS]), plain.eyes.right_rgb.shape)
    spots = [SpectralSpot(center, radius, nm, 1., PULSE_TICKS) for nm in SPECTRAL_BANDS_NM]
    cameras, samples, stored = [], [], {}
    initial = []
    restore_exact = False
    for band, spot in enumerate(spots):
        flight = make_flight(spot)
        initial.append(flight.checkpoint())
        exposures = []
        while flight.cockpit.observe().tick <= PULSE_TICKS[1]:
            flight.advance()
            current = flight.pilot.eyes
            if current is not flight.eyes:
                raise AssertionError('pilot received a different exposure from the physical renderer')
            if exposures and exposures[-1].tick == current.tick:
                continue
            exposures.append(current)
            if current.tick == PULSE_TICKS[0] and band == 0:
                parent = flight.checkpoint()
                child = make_flight(spot)
                child.restore(parent)
                while child.cockpit.observe().tick <= current.tick + child.eye_ticks:
                    child.advance()
                saved_child = child.eyes
            if current.tick == PULSE_TICKS[0] + flight.eye_ticks and band == 0:
                restore_exact = current.tick == saved_child.tick and all(
                    getattr(current, name).tobytes() == getattr(saved_child, name).tobytes()
                    for name in ('left_rgb', 'right_rgb', 'left_spectral', 'right_spectral'))
        pixel_levels = np.stack([flux_at_rays(frame, sampler) for frame in exposures])
        ticks = [frame.tick for frame in exposures]
        on = np.array([PULSE_TICKS[0] <= tick < PULSE_TICKS[1] for tick in ticks])
        if (ticks != [0, 200, 400, 600] or np.any(pixel_levels[~on]) or
                np.any(pixel_levels[:, :, 1 - band]) or np.any(pixel_levels[:, 1]) or
                np.min(pixel_levels[on, 0, band]) < .3):
            raise AssertionError(f'phase, selected ray, or spectral band was wrong: {pixel_levels.tolist()}')
        cameras.append(exposures)
        samples.append(pixel_levels.tolist())
        for side in ('left', 'right'):
            stored[f'{spot.wavelength_nm}_{side}_spectral'] = np.stack(
                [getattr(frame, f'{side}_spectral') for frame in exposures])
    for uv, green in zip(*cameras):
        if (uv.tick != green.tick or not np.array_equal(uv.right_spectral[..., 0], green.right_spectral[..., 1]) or
                not np.array_equal(uv.left_spectral[..., 0], green.left_spectral[..., 1]) or
                not np.array_equal(uv.right_rgb, green.right_rgb) or not np.array_equal(uv.left_rgb, green.left_rgb)):
            raise AssertionError('equal-flux inputs altered geometry, dose or visible context')
    wrong = make_flight(spots[1])
    try:
        wrong.restore(initial[0])
    except ValueError as exc:
        if 'different spectral emitter' not in str(exc) or wrong.cockpit.observe().tick != 0:
            raise
    else:
        raise AssertionError('a different emitter accepted the checkpoint')
    rebuilt = make_flight(spots[0], start_tick=500).checkpoint()
    initial_identity = physical_start_sha256(initial[0])
    if (not restore_exact or physical_start_sha256(rebuilt) != initial_identity or
            physical_start_sha256(initial[1]) == initial_identity or
            plain.eyes.left_spectral is not None or plain.eyes.right_spectral is not None or
            not np.array_equal(plain.eyes.right_rgb, cameras[0][0].right_rgb)):
        raise AssertionError('snapshot, lesson identity, or legacy optical input changed')

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'spectral_frames.npz', tick=ticks, **stored)
    result = {'scope': 'physical cockpit narrowband exposure at eye-frame input; neutral pilot, no neural transduction',
              'registration_sha256': REGISTRATION, 'wavelength_nm': SPECTRAL_BANDS_NM, 'observed_ticks': ticks,
              'pulse_ticks': PULSE_TICKS, 'relative_flux_at_lit_pixel': 1.0,
              'spot_center_xz_mm': center, 'radius_mm': radius, 'candidate_r7_bodies': R7_CANDIDATES,
              'candidate_ray_rows': LENS_ROWS, 'r7_ray_samples_by_source_time_ray_band': samples,
              'equal_per_pixel_dose_both_eyes': True, 'same_rgb_context': True,
              'restart_exact': restore_exact, 'wrong_emitter_restore_rejected': True,
              'planned_start_binds_emitter': True,
              'frames_sha256': sha256((output / 'spectral_frames.npz').read_bytes()).hexdigest()}
    (output / 'spectral_result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                                encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'assets', 'registration', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.assets, args.registration, args.output)
