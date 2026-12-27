"""Linear-light scene at the fly's eye origins inside the simplified cabin."""

from dataclasses import dataclass
import math

import numpy as np


SPECTRAL_BANDS_NM = (375, 517)
LANDING_PAD_RING_RGB = (.95, .79, .08)


def landing_pad_image_centroid(rgb):
    """Measure the visible pad ring in one image, with no world coordinates."""
    rows, columns = np.nonzero(np.all(np.abs(rgb - LANDING_PAD_RING_RGB) < .003, axis=-1))
    if not rows.size:
        return None
    return float(rows.mean()), float(columns.mean()), int(rows.size)


@dataclass(frozen=True, slots=True)
class SpectralSpot:
    """A fixed circular emitter on the side instrument, in cabin coordinates.

    Flux is relative. The two band images represent only the added stimulus,
    independently of the visible context and its RGB brightness.
    """

    center_xz_mm: tuple[float, float]
    radius_mm: float
    wavelength_nm: int
    relative_flux: float
    pulse_ticks: tuple[int, int]

    def __post_init__(self):
        if (type(self.center_xz_mm) is not tuple or len(self.center_xz_mm) != 2 or
                not all(math.isfinite(v) for v in (*self.center_xz_mm, self.radius_mm, self.relative_flux)) or
                self.radius_mm <= 0 or not 0 < self.relative_flux <= 1 or self.wavelength_nm not in SPECTRAL_BANDS_NM or
                type(self.pulse_ticks) is not tuple or len(self.pulse_ticks) != 2 or
                any(type(tick) is not int for tick in self.pulse_ticks) or
                not 0 <= self.pulse_ticks[0] < self.pulse_ticks[1]):
            raise ValueError("invalid narrowband side-instrument emitter")


class CockpitOptics:
    """Render a panorama per eye with a window and an occluding instrument panel.

    The cabin coordinates are millimetres, +X forward, +Y left, +Z up. World
    offsets and movement are in metres. The panorama is inside each eye's
    measured frame, with longitude measured from +X towards +Y.
    """

    ALTIMETER_Y_OFFSET_MM = 0.
    FRONT_WINDOW_BOTTOM_MM = -1.65
    SIDE_ATTITUDE_Y = -1.35
    SIDE_ATTITUDE_X = (-.24, 1.30)
    SIDE_ATTITUDE_Z = (.12, 2.45)

    def __init__(self, neutral_eye_center_mm, *, width=192, height=96, side_attitude_panel=False,
                 spectral_spot=None, front_altimeter=False, altimeter_dither=False, wide_altimeter=False,
                 altimeter_tape=False, indexed_altimeter=False, altimeter_start_s=0.):
        if type(side_attitude_panel) is not bool:
            raise ValueError("side_attitude_panel must be a boolean")
        self.side_attitude_panel = side_attitude_panel
        if type(front_altimeter) is not bool:
            raise ValueError("front_altimeter must be a boolean")
        self.front_altimeter = front_altimeter
        if type(altimeter_dither) is not bool or (altimeter_dither and not front_altimeter):
            raise ValueError("altimeter dither requires the front altimeter")
        self.altimeter_dither = altimeter_dither
        if type(wide_altimeter) is not bool or (wide_altimeter and not front_altimeter):
            raise ValueError("wide altimeter requires the front altimeter")
        self.wide_altimeter = wide_altimeter
        if type(altimeter_tape) is not bool or (altimeter_tape and not wide_altimeter):
            raise ValueError("altimeter tape requires the wide altimeter")
        self.altimeter_tape = altimeter_tape
        if type(indexed_altimeter) is not bool or (indexed_altimeter and not wide_altimeter):
            raise ValueError("indexed altimeter requires the wide altimeter")
        self.indexed_altimeter = indexed_altimeter
        if not math.isfinite(altimeter_start_s) or altimeter_start_s < 0 or (altimeter_start_s and not indexed_altimeter):
            raise ValueError("a delayed altimeter display requires indexed optics and a finite nonnegative start")
        self.altimeter_start_s = altimeter_start_s
        if spectral_spot is not None:
            if not isinstance(spectral_spot, SpectralSpot) or not side_attitude_panel:
                raise ValueError("the spectral emitter belongs to the side instrument")
            x, z = spectral_spot.center_xz_mm
            r = spectral_spot.radius_mm
            if (not self.SIDE_ATTITUDE_X[0] < x - r < x + r < self.SIDE_ATTITUDE_X[1] or
                    not self.SIDE_ATTITUDE_Z[0] < z - r < z + r < self.SIDE_ATTITUDE_Z[1]):
                raise ValueError("spectral emitter extends beyond the instrument face")
        self.spectral_spot = spectral_spot
        self.center = np.array(neutral_eye_center_mm, dtype=np.float64)
        if self.center.shape != (3,) or not np.isfinite(self.center).all():
            raise ValueError("invalid neutral eye centre")
        if width < 16 or height < 8:
            raise ValueError("panorama resolution is too small")
        lon = ((np.arange(width) + 0.5) / width - .5) * (2 * math.pi)
        lat = (.5 - (np.arange(height) + 0.5) / height) * math.pi
        longitude, latitude = np.meshgrid(lon, lat)
        self.rays = np.stack((np.cos(latitude) * np.cos(longitude),
                              np.cos(latitude) * np.sin(longitude),
                              np.sin(latitude)), axis=-1)

    def _eye_rays(self, eye_origin_mm, eye_rotation):
        origin = np.asarray(eye_origin_mm) - self.center
        if origin.shape != (3,) or not np.isfinite(origin).all() or origin[0] >= 1.5:
            raise ValueError("eye is outside the modelled side of the cabin")
        rotation = np.asarray(eye_rotation).reshape(3, 3)
        return origin, self.rays @ rotation.T

    def frame(self, *, craft, craft_rotation, target_xy, eye_origin_mm, eye_rotation):
        origin, rays = self._eye_rays(eye_origin_mm, eye_rotation)
        return self._radiance(craft, craft_rotation, target_xy, origin, rays)

    def facet_samples(self, craft, craft_rotation, target_xy, origins_mm, directions, *, regions=False):
        """Trace an array of rays with individual camera origins against the same scene."""
        if self.spectral_spot is not None:
            raise ValueError("facet sensor expects the linear RGB scene")
        if (origins_mm.shape != directions.shape or directions.ndim != 2 or directions.shape[1] != 3
                or not np.isfinite(origins_mm).all() or not np.isfinite(directions).all()):
            raise ValueError("expected finite ray pairs")
        origin = (origins_mm - self.center).T
        if np.any(origin[0] >= 1.5):
            raise ValueError("facet origin outside cabin")
        return self._radiance(craft, craft_rotation, target_xy, origin, directions, regions=regions)

    def _radiance(self, craft, craft_rotation, target_xy, origin, rays, *, regions=False):
        out = np.empty(rays.shape, dtype=np.float32)
        out[...] = (.026, .032, .04)

        forward, distance = self.front_intersection(origin, rays)
        y = origin[1] + distance * rays[..., 1]
        z = origin[2] + distance * rays[..., 2]
        window = forward & (np.abs(y) < 1.5) & (z > self.FRONT_WINDOW_BOTTOM_MM) & (z < 1.05)
        panel = forward & (y > -1.62) & (y < -.15) & (z > -.99) & (z < -.27)
        gauge_y = y - self.ALTIMETER_Y_OFFSET_MM
        altimeter = forward & (gauge_y > -.59) & (gauge_y < -.16) & (z > -.43) & (z < -.10)
        if self.wide_altimeter:
            altimeter = forward & (gauge_y > -1.15) & (gauge_y < -.10) & (z > -.63) & (z < .07)
        window &= ~panel
        if self.front_altimeter:
            window &= ~altimeter
        if np.any(window):
            base = origin if origin.ndim == 1 else origin[:, window].T
            out[window] = self._outside(craft, craft_rotation, base, rays[window], target_xy)
        out[panel] = (.075, .086, .072)

        up_cosine = float(craft_rotation[2, 2])
        forward_tilt = math.atan2(float(craft_rotation[0, 2]), up_cosine)
        side_tilt = math.atan2(float(craft_rotation[1, 2]), up_cosine)
        for index, value in enumerate((craft.foot_clearance / 8.0,
                                      (craft.velocity[2] + 2.0) / 4.0)):
            if index == 0 and self.front_altimeter:
                continue
            lower = -.58 if index == 0 else -.88
            self._gauge(out, panel, y, z, lower, value)
        # Horizon marker inside the last gauge slot. Its slope shows lateral tilt.
        attitude = panel & (y > -.65)
        pitch = float(np.clip(forward_tilt / .35, -1.0, 1.0))
        roll = float(np.clip(side_tilt / .35, -1.0, 1.0))
        line = -.64 + .23 * pitch + .6 * roll * (y + .4)
        out[attitude & (z > line)] = (.09, .20, .35)
        out[attitude & (z <= line)] = (.34, .18, .08)
        out[attitude & (np.abs(z - line) <= .022)] = (.86, .86, .72)
        if self.front_altimeter:
            # The inset face is on the same front plane as the window.
            out[altimeter] = (.05, .06, .055)
        if self.front_altimeter and craft.time >= self.altimeter_start_s:
            clearance = craft.foot_clearance
            if self.altimeter_dither:
                clearance += .2 * math.sin(math.tau * 5. * craft.time)
            height = float(np.clip(clearance / 2., 0., 1.))
            needle_z = -.39 + .25 * height
            if self.wide_altimeter:
                needle_z = -.55 + .53 * height
                # The tape slides behind the fixed bezel with the same calibrated displacement.
                if self.altimeter_tape:
                    tape = altimeter & (gauge_y > -.98) & (gauge_y < -.19)
                    stripe = np.remainder(z - needle_z, .21) < .085
                    out[tape & stripe] = (.58, .53, .43)
                out[altimeter & (abs(z - needle_z) < .055)] = (.92, .86, .66)
                if self.indexed_altimeter:
                    # Fixed bezel references sit outside the needle's travel lane.
                    bezel = altimeter & ((gauge_y > -.37) if self.ALTIMETER_Y_OFFSET_MM else (gauge_y < -.88))
                    out[bezel & (abs(z + .55) < .038)] = (.14, .91, .30)
                    out[bezel & (abs(z + .02) < .038)] = (.69, .19, .91)
            else:
                out[altimeter & (abs(z - needle_z) < .028)] = (.92, .86, .66)
        if self.side_attitude_panel:
            self._side_attitude(out, origin, rays, forward, distance, forward_tilt,
                                craft.angular_velocity[1])
        if regions:
            if self.front_altimeter or self.side_attitude_panel:
                raise ValueError('region census only covers the original panel')
            # Only used by the scorer. No labels travel in the retinal packet.
            labels=np.zeros(window.shape,np.uint8)
            labels[window]=1
            labels[panel]=2
            labels[attitude]=3
            return out,labels
        return out

    def spectral_frame(self, *, tick, eye_origin_mm, eye_rotation):
        spot = self.spectral_spot
        if spot is None:
            return None
        photons = np.zeros((*self.rays.shape[:2], len(SPECTRAL_BANDS_NM)), dtype=np.float32)
        if spot.pulse_ticks[0] <= tick < spot.pulse_ticks[1]:
            origin, rays = self._eye_rays(eye_origin_mm, eye_rotation)
            forward, front_distance = self.front_intersection(origin, rays)
            face, distance = self.side_attitude_intersection(origin, rays, forward, front_distance)
            x = origin[0] + distance * rays[..., 0] - spot.center_xz_mm[0]
            z = origin[2] + distance * rays[..., 2] - spot.center_xz_mm[1]
            rays_on_spot = face & (x*x + z*z <= spot.radius_mm**2)
            photons[rays_on_spot, SPECTRAL_BANDS_NM.index(spot.wavelength_nm)] = spot.relative_flux
        photons.setflags(write=False)
        return photons

    @staticmethod
    def front_intersection(origin, rays):
        forward = rays[..., 0] > 1e-8
        distance = np.divide(1.5 - origin[0], rays[..., 0], out=np.zeros_like(forward, dtype=float),
                             where=forward)
        return forward, distance

    def side_attitude_intersection(self, origin, rays, front_hits, front_distance):
        """Intersect the right instrument plane using center-relative cabin coordinates."""
        # Inward-facing instrument on the right wall. The rays reach the panel
        # only where its rectangular surface is the nearest intersection.
        towards = (rays[..., 1] < -1e-8) & (origin[1] > self.SIDE_ATTITUDE_Y)
        distance = np.divide(self.SIDE_ATTITUDE_Y - origin[1], rays[..., 1],
                             out=np.zeros_like(front_distance), where=towards)
        visible = towards & (~front_hits | (distance < front_distance))
        x = origin[0] + distance * rays[..., 0]
        z = origin[2] + distance * rays[..., 2]
        xmin, xmax = self.SIDE_ATTITUDE_X
        zmin, zmax = self.SIDE_ATTITUDE_Z
        face = visible & (x > xmin) & (x < xmax) & (z > zmin) & (z < zmax)
        return face, distance

    @property
    def side_attitude_center_mm(self):
        return self.center + [sum(self.SIDE_ATTITUDE_X) / 2, self.SIDE_ATTITUDE_Y, sum(self.SIDE_ATTITUDE_Z) / 2]

    def _side_attitude(self, out, origin, rays, front_hits, front_distance, pitch_rad, pitch_rate_rad_s):
        face, distance = self.side_attitude_intersection(origin, rays, front_hits, front_distance)
        x = origin[0] + distance * rays[..., 0]
        z = origin[2] + distance * rays[..., 2]

        # A vertically moving horizontal index with a broad graduated backdrop.
        # Pitch only positions this simulated instrument. Consumers get photons
        # represented by linear-light pixels at physical camera rays.
        index_z = 1.0 + .90 * float(np.clip(pitch_rad, -.45, .45))
        delta = abs(z[face] - index_z)
        shade = (.76 - .24 * delta).astype(np.float32)
        shade[delta < .024] = .95
        out[face] = shade[:, None]
        scale = face & (x < self.SIDE_ATTITUDE_X[0] + .075)
        marks = abs((z - 1.0) / .13 - np.round((z - 1.0) / .13)) < .13
        out[scale] = (.042, .047, .048)
        out[scale & marks] = (.82, .85, .80)

    @staticmethod
    def _gauge(out, panel, y, z, lower, value):
        scale = panel & (y > -1.52) & (y < -.73) & (z > lower) & (z < lower + .22)
        fraction = (y + 1.52) / .79
        out[scale & (np.abs(fraction * 5 - np.round(fraction * 5)) < .055)] = (.36, .39, .26)
        needle = np.abs(fraction - (.12 + .76 * np.clip(value, 0, 1))) < .09
        out[scale & needle] = (.92, .77, .15)

    @staticmethod
    def _outside(craft, craft_rotation, origin_mm, rays, target_xy):
        offset = np.array([.30, 0.0, .66]) + origin_mm * .001
        eye = np.asarray(craft.position) + (craft_rotation @ offset if offset.ndim == 1
                                          else offset @ craft_rotation.T)
        direction = rays @ craft_rotation.T
        rgb = np.broadcast_to([.009, .014, .027], (len(direction), 3)).copy()
        down = direction[:, 2] < -1e-7
        ground_eye = eye if eye.ndim == 1 else eye[down]
        xy = ground_eye[..., :2] - (ground_eye[..., 2, None] / direction[down, 2, None]) * direction[down, :2]
        checker = (np.floor(xy[:, 0] / 1.5) + np.floor(xy[:, 1] / 1.5)) % 2
        shades = .19 + .10 * checker
        ground = shades[:, None] * [1.0, .92, .77]
        distance2 = np.sum((xy - target_xy)**2, axis=1)
        ground[(distance2 >= .68**2) & (distance2 < 1.3**2)] = LANDING_PAD_RING_RGB
        ground[distance2 < .68**2] = (.41, .33, .046)
        rgb[down] = ground
        return rgb
