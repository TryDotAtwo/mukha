"""Candidate two-column retinal input from physical cabin eye frames."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .flight_vision import BODY_COUNT, BODY_IDS_SHA256, _EyeSampler, _pinned_bytes
from .resident_pilot import compact_indices


PANEL_GAIN_MV = .10  # legacy two-column hypothesis, uncalibrated
R8_BODIES = (231360, 192346)
NEAREST_FORWARD_LENSES = (695, 540)
REGISTRATION_SHA256 = '1dc96d18adf30f5dbc90b5acaaa84a6f1dac61455aa62ecae87c23e60ea0ce08'


class R8PanelVision:
    """Take an achromatic relative radiance step, with a frozen measured baseline.

    Each spatial sample represents a candidate fixed-spectrum emitter with
    the selected intensity, in arbitrary units. No measured Rh6 gain is
    implied by the RGB mean or by the point drive conversion.
    """

    def __init__(self, body_ids_path, registration_path, neutral_eyes, *, lenses=NEAREST_FORWARD_LENSES,
                 gain_mv_per_tick=PANEL_GAIN_MV):
        body_ids_path = Path(body_ids_path)
        _pinned_bytes(body_ids_path, BODY_IDS_SHA256)
        ids = np.load(body_ids_path, mmap_mode='r', allow_pickle=False)
        registration = json.loads(_pinned_bytes(registration_path, REGISTRATION_SHA256))
        self._gain = float(gain_mv_per_tick)
        if ids.shape != (BODY_COUNT,) or not np.isfinite(self._gain) or self._gain <= 0:
            raise ValueError('invalid R8 graph or drive conversion')
        if len(lenses) != len(R8_BODIES):
            raise ValueError('one registered candidate ray per R8 body is required')
        resolved = compact_indices(ids, R8_BODIES)
        order = np.argsort(resolved)
        self.indices = np.frombuffer(np.array(resolved, dtype='<i8')[order].tobytes(), dtype='<i8')
        self._bodies = tuple(R8_BODIES[i] for i in order)
        self._lenses = tuple(int(lenses[i]) for i in order)
        angles = []
        rows = {row['r8y']: row['candidate_rays'] for row in registration['results']}
        for body, lens in zip(self._bodies, self._lenses):
            selected = next((r for r in rows[body] if r['right_lens_author_row'] == lens), None)
            if selected is None:
                raise ValueError(f'candidate ray {lens} is unavailable for R8 {body}')
            angles.append([selected['azimuth_deg'], selected['elevation_deg']])
        self._shape = (96, 192, 3)
        self._sampler = _EyeSampler(np.array(angles), self._shape)
        self._baseline = self.radiance(neutral_eyes)
        self._metadata = {'scope': 'candidate monochromatic radiance proxy, no spectral or voltage calibration',
                          'body_ids': self._bodies, 'lenses': self._lenses,
                          'registration_sha256': REGISTRATION_SHA256, 'gain_mv_per_tick': self._gain,
                          'neutral_right_rgb_sha256': hashlib.sha256(neutral_eyes.right_rgb).hexdigest(),
                          'neutral_radiance': self._baseline.tolist()}
        self.identity = hashlib.sha256(json.dumps(self._metadata, sort_keys=True).encode()).hexdigest()

    def metadata(self):
        return dict(self._metadata)

    def radiance(self, eyes):
        rgb = eyes.right_rgb
        if (not isinstance(rgb, np.ndarray) or rgb.shape != self._shape or rgb.dtype != np.float32 or
                not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
            raise ValueError('R8 requires the physical linear-light right eye frame')
        return self._sampler.sample(rgb)

    def project(self, eyes):
        return self.indices, self._gain * (self.radiance(eyes) - self._baseline)
