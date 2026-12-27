"""Hypothesis-only visual point drive for the MaleCNS simplified-flight pilot.

Retain R1-R6 whose direct L1 and L2 paths agree in the pinned graph. The
default map is a provisional affine projection. The optional registered
profile uses independent left and right MaleCNS column tables. The RGB mean and its linear gain are engineering
assumptions. The point increment goes to the identified R1-R6 cells, and L2
receives only inputs already present in the graph. This adapter supplies no
calibrated phototransduction or measured optical axes.
"""

import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PATH_STATUS_SHA256 = "152ccae1316db68e1b97475d89e2afbcebdb9af5205a27e0a37fd44139de42e4"
BODY_IDS_SHA256 = "6bad3ab247ccb08f958962dd2a3da97289822bb4fe1e345a936db1c8741e05f8"
BODY_COUNT = 167216
R16_COUNT = 3377
CONSISTENT_R16_COUNT = 3132
DEFAULT_DV_MV = .25
_AZIMUTH_CENTER_DEG = 20.0
_AZIMUTH_HALF_SPAN_DEG = 30.0
_ELEVATION_HALF_SPAN_DEG = 38.0
_RGB_COEFFICIENTS = (1 / 3, 1 / 3, 1 / 3)
_SCHEMA = "mukha.simplified-flight.r16-point-drive.hypothesis.v1"


def _pinned_bytes(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"unexpected source bytes: {path}")
    return raw


def _receptors(path_status_csv, body_ids_npy):
    source = _pinned_bytes(path_status_csv, PATH_STATUS_SHA256)
    ids = np.load(BytesIO(_pinned_bytes(body_ids_npy, BODY_IDS_SHA256)), allow_pickle=False)
    if ids.shape != (BODY_COUNT,) or ids.dtype.kind not in "iu":
        raise ValueError("wrong MaleCNS compact body ID array")
    seen = set()
    eligible = []
    for record in csv.DictReader(StringIO(source.decode("utf-8"), newline="")):
        index, body_id = int(record["r16_graph_index"]), int(record["r16_body_id"])
        if not 0 <= index < len(ids) or int(ids[index]) != body_id or index in seen:
            raise ValueError("R1-R6 body IDs disagree with the active graph indices")
        seen.add(index)
        if record["status"] != "both_agree":
            continue
        side = record["supported_side"]
        if (side not in {"L", "R"} or side != record["root_side"] or
                record["l1_column_count"] != "1" or record["l2_column_count"] != "1" or
                record["supported_coordinate_in_accepted_index"] != "True"):
            raise ValueError("eligible R1-R6 row has an inconsistent same-side column assignment")
        eligible.append((index, body_id, side, int(record["supported_hex1"]), int(record["supported_hex2"])))
    if len(seen) != R16_COUNT or len(eligible) != CONSISTENT_R16_COUNT:
        raise ValueError("wrong R1-R6 path coverage")
    return sorted(eligible)


def _angles_deg(hexes, sign, *, author_vertical=False):
    # Working axial basis where (1,0), (0,1), and (1,1) are adjacent.
    # The projected extents and orientation are selected constants; the source
    # medulla grid does not define absolute ommatidial viewing directions.
    axes = hexes @ np.array([[1., 0.], [-.5, math.sqrt(3.) / 2.]])
    if author_vertical:
        # MaleCNS column_coord.pdf defines dorsal V along +hex1 and +hex2.
        # This changes only axis orientation; eye-ray scales are still provisional.
        axes[:, 1] = hexes.sum(axis=1)
    lo, hi = axes.min(axis=0), axes.max(axis=0)
    if np.any(lo == hi):
        raise ValueError("degenerate retinotopic projection bounds")
    unit = 2 * (axes - lo) / (hi - lo) - 1
    return np.column_stack((sign * (_AZIMUTH_CENTER_DEG + _AZIMUTH_HALF_SPAN_DEG * unit[:, 0]),
                            _ELEVATION_HALF_SPAN_DEG * unit[:, 1]))


class _EyeSampler:
    def __init__(self, angles_deg, image_shape):
        height, width, _ = image_shape
        longitude, latitude = angles_deg.T
        u = (longitude / 360 + .5) * width - .5
        v = np.clip((.5 - latitude / 180) * height - .5, 0, height - 1)
        u0, v0 = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        dx, dy = u - u0, v - v0
        u1, v1 = (u0 + 1) % width, np.minimum(v0 + 1, height - 1)
        u0 %= width
        self.rows = np.column_stack((v0, v0, v1, v1))
        self.columns = np.column_stack((u0, u1, u0, u1))
        self.weights = np.column_stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))

    def sample(self, rgb):
        pixels = rgb[self.rows, self.columns] @ _RGB_COEFFICIENTS
        return (pixels * self.weights).sum(axis=1)


class _ApertureSampler:
    """Spherical Gaussian acceptance at pixel centres, normalized over solid angle."""
    def __init__(self,angles_deg,image_shape,fwhm_deg):
        from scipy.sparse import csr_matrix
        height,width,_=image_shape
        # Map equal anatomical columns once. Receptors still own distinct chemistry.
        angles,self.column=np.unique(angles_deg,axis=0,return_inverse=True)
        self.column=self.column.ravel()
        az=((np.arange(width)+.5)/width-.5)*(2*math.pi)
        edges=(.5-np.arange(height+1)/height)*math.pi
        el=.5*(edges[1:]+edges[:-1])
        scale=(np.sin(edges[:-1])-np.sin(edges[1:]))[:,None]
        rows=[0]
        values=[]
        columns=[]
        for a,b in np.deg2rad(angles):
            dot=(np.sin(el)[:,None]*np.sin(b)
                 +np.cos(el)[:,None]*np.cos(b)*np.cos(az-a))
            r=np.arccos(np.clip(dot,-1.,1.))/np.deg2rad(fwhm_deg)
            weights=(scale*np.exp(-4*np.log(2.)*r*r)).ravel()
            ix=np.flatnonzero(weights)
            if not len(ix):raise ValueError('angular acceptance unresolved by panorama')
            columns.append(ix)
            values.append(weights[ix]/weights.sum())
            rows.append(rows[-1]+len(ix))
        self.weights=csr_matrix((np.concatenate(values),np.concatenate(columns),rows),
                                shape=(len(angles),width*height))

    def sample(self,rgb):
        y=rgb.reshape(-1,3) @ _RGB_COEFFICIENTS
        return (self.weights @ y)[self.column]


class FlightVision:
    @classmethod
    def from_files(cls, path_status_csv, body_ids_npy, *, image_shape=(96, 192, 3), drive_max_mv=DEFAULT_DV_MV,
                   author_vertical=False, ray_profile=None, ray_folder=None, aperture_deg=None):
        return cls(path_status_csv, body_ids_npy, image_shape=image_shape, drive_max_mv=drive_max_mv,
                   author_vertical=author_vertical, ray_profile=ray_profile, ray_folder=ray_folder, aperture_deg=aperture_deg)

    def __init__(self, path_status_csv, body_ids_npy, *, image_shape=(96, 192, 3), drive_max_mv=DEFAULT_DV_MV,
                 author_vertical=False, ray_profile=None, ray_folder=None, aperture_deg=None):
        self.image_shape = tuple(image_shape)
        if (len(self.image_shape) != 3 or self.image_shape[-1] != 3 or
                any(type(value) is not int or value < 2 for value in self.image_shape)):
            raise ValueError("image_shape must be a height, width and three RGB channels")
        self.drive_max_mv = float(drive_max_mv)
        if not math.isfinite(self.drive_max_mv) or self.drive_max_mv <= 0:
            raise ValueError("drive_max_mv must be finite and positive")
        if type(author_vertical) is not bool:
            raise ValueError("column vertical axis selection must be boolean")
        self.author_vertical = author_vertical
        receptors = _receptors(path_status_csv, body_ids_npy)
        self.indices = np.array([row[0] for row in receptors], dtype=np.int64)
        self.body_ids = np.array([row[1] for row in receptors], dtype=np.int64)
        self.indices.setflags(write=False)
        self.body_ids.setflags(write=False)
        hexes = np.array([row[3:] for row in receptors], dtype=np.float64)
        sides = np.array([row[2] for row in receptors])
        self._left = sides == "L"
        self._right = sides == "R"
        if aperture_deg is not None and (ray_profile!='mcns' or isinstance(aperture_deg,bool)
                                         or not math.isfinite(aperture_deg) or aperture_deg<=0):
            raise ValueError('angular acceptance requires registered rays and a positive FWHM')
        self.aperture_deg=None if aperture_deg is None else float(aperture_deg)
        self.ray_profile = ray_profile
        self._registration = None
        self._known = np.ones(len(sides), dtype=bool)
        if ray_profile not in (None, 'mcns', 'affine-supported'):
            raise ValueError("unknown retinal ray profile")
        if ray_profile is None and ray_folder is not None or ray_profile == 'mcns' and author_vertical:
            raise ValueError("incompatible retinal calibration options")
        if ray_profile is not None:
            from .column_rays import registration
            angles, self._known, self._registration = registration(receptors, ray_folder)
        # An affine comparison on the same support must use the exact old
        # angular bounds before masking. Re-scaling would change the control.
        self._masks = (self._left & self._known, self._right & self._known)
        if ray_profile == 'mcns':
            if aperture_deg is None:
                self._samplers = tuple(_EyeSampler(angles[mask], self.image_shape) for mask in self._masks)
            else:
                self._samplers = tuple(_ApertureSampler(angles[m],self.image_shape,self.aperture_deg)
                                       for m in self._masks)
        else:
            self._samplers = tuple(
                _EyeSampler(_angles_deg(hexes[mask], sign, author_vertical=author_vertical)[self._known[mask]],
                            self.image_shape)
                for mask, sign in ((self._left, 1.), (self._right, -1.)))
        # Derived angle statistics can differ across libm implementations.
        # Pin the source files, transformation and column selection instead.
        config = self.metadata()
        if self._registration is not None:
            from .column_rays import BLOBS
            config["registration"] = self.registration_configuration(config["registration"])
            config["upstream_blobs"] = BLOBS
        self.identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def registration_configuration(registration):
        import copy
        descriptor = copy.deepcopy(registration)
        for side in descriptor["coverage"].values():
            side.pop("longitude_median_deg")
            side.pop("elevation_extent_deg")
        return descriptor

    def metadata(self):
        result = {"schema": _SCHEMA, "biological_acceptance": False,
                "body_ids_sha256": BODY_IDS_SHA256, "path_status_sha256": PATH_STATUS_SHA256,
                "body_count": BODY_COUNT, "r16_source_count": R16_COUNT, "eligible_receptors": len(self.indices),
                "left_receptors": int(self._left.sum()), "right_receptors": int(self._right.sum()),
                "selection": "R1-R6 with agreeing single L1 and L2 medulla columns in the accepted graph",
                "image_shape": self.image_shape, "image_format": "per-eye equirectangular linear RGB float32",
                "geometry_assumption": "per-side min/max normalization of (hex1-hex2/2, sqrt(3)*hex2/2); "
                                       "same column within one side shares a ray; +hex2 toward upper panorama",
                "azimuth_center_deg": _AZIMUTH_CENTER_DEG, "azimuth_half_span_deg": _AZIMUTH_HALF_SPAN_DEG,
                "elevation_half_span_deg": _ELEVATION_HALF_SPAN_DEG, "right_azimuth_mirrors_left": True,
                "rgb_coefficients": _RGB_COEFFICIENTS, "drive_max_mv_per_resident_tick": self.drive_max_mv,
                "nominal_resident_tick_ms": .1, "direct_l2_drive": False}
        if self.author_vertical:
            result["geometry_assumption"] = ("per-side min/max normalization of (hex1-hex2/2, hex1+hex2); "
                                             "author MaleCNS V orientation, provisional horizontal and spans")
        if self._registration is not None:
            import copy
            result['schema'] = 'mukha.simplified-flight.r16-column-ray.v1'
            result['ray_profile'] = self.ray_profile
            result['registration'] = copy.deepcopy(self._registration)
            if self.ray_profile == 'mcns':
                for key in ('azimuth_center_deg','azimuth_half_span_deg','elevation_half_span_deg',
                            'right_azimuth_mirrors_left'):
                    del result[key]
                result['geometry_assumption'] = 'upstream column rays expressed in the two eye camera frames'
        if self.aperture_deg is not None:
            result['angular_acceptance']={'fwhm_deg':self.aperture_deg,
                                          'model':'spherical Gaussian, pixel centres weighted by solid angle'}
        return result

    def _rgb(self, image, side):
        rgb = np.asarray(image)
        if (rgb.shape != self.image_shape or rgb.dtype != np.float32 or not np.isfinite(rgb).all() or
                rgb.min() < 0 or rgb.max() > 1):
            raise ValueError(f"{side} eye must be a finite float32 linear RGB panorama in [0, 1]")
        return rgb

    def registered_mask(self):
        """Optically supported rows in project() order. Other rows stay dark."""
        return self._known.copy()

    def sample_relative(self, eyes):
        """Read registered linear RGB, independent of the legacy voltage scale."""
        left = self._rgb(eyes.left_rgb, "left")
        right = self._rgb(eyes.right_rgb, "right")
        values = np.zeros(len(self.indices), dtype=np.float64)
        values[self._masks[0]] = self._samplers[0].sample(left)
        values[self._masks[1]] = self._samplers[1].sample(right)
        return np.clip(values, 0., 1.)

    def project(self, eyes):
        """Legacy point drive in mV per step."""
        return self.indices, self.sample_relative(eyes) * self.drive_max_mv

    def drive_into(self, eyes, output):
        """Fill one dedicated, caller-owned dense resident point-drive row in place."""
        if (not isinstance(output, np.ndarray) or output.shape != (BODY_COUNT,) or
                output.dtype != np.float64 or not output.flags.c_contiguous or not output.flags.writeable):
            raise ValueError("output must be one writable contiguous FP64 point-drive row")
        indices, values = self.project(eyes)
        output.fill(0.)
        output[indices] = values
        return output


def preflight(path_status_csv, body_ids_npy):
    """Use actual optical masks and pinned anatomy with two clamped pose inputs."""
    from .optics import CockpitOptics

    class WindowCovered(CockpitOptics):
        @staticmethod
        def _outside(craft, craft_rotation, origin_mm, rays, target_xy):
            return np.zeros_like(rays)

    vision = FlightVision.from_files(path_status_csv, body_ids_npy)
    optics = CockpitOptics((0., 0., 0.))
    covered = WindowCovered((0., 0., 0.))
    craft = SimpleNamespace(position=(0., 0., 4.), foot_clearance=2.76, velocity=(0., 0., -.2))

    def frame(angle, camera=optics):
        cos, sin = math.cos(angle), math.sin(angle)
        tilt = np.array([[cos, 0., sin], [0., 1., 0.], [-sin, 0., cos]])
        images = [camera.frame(craft=craft, craft_rotation=tilt, target_xy=(4., 1.),
                               eye_origin_mm=(0., side * .20, -.05), eye_rotation=np.eye(3))
                  for side in (1, -1)]
        return SimpleNamespace(tick=0, left_rgb=images[0], right_rgb=images[1])

    plus = frame(math.radians(20))
    minus = frame(math.radians(-20))
    window_covered = frame(math.radians(20), covered)
    indices, a = vision.project(plus)
    _, b = vision.project(minus)
    _, c = vision.project(window_covered)
    black = np.zeros(vision.image_shape, dtype=np.float32)
    _, left_only = vision.project(SimpleNamespace(left_rgb=plus.left_rgb, right_rgb=black))
    _, right_only = vision.project(SimpleNamespace(left_rgb=black, right_rgb=plus.right_rgb))

    invalid_eyes_rejected = 0
    for broken in (SimpleNamespace(left_rgb=black[:-1], right_rgb=black),
                   SimpleNamespace(left_rgb=black, right_rgb=black[:, :-1])):
        try:
            vision.project(broken)
        except ValueError:
            invalid_eyes_rejected += 1

    dense = vision.drive_into(plus, np.empty(BODY_COUNT, dtype=np.float64))
    changed = {"L": int(np.count_nonzero(np.abs(a[vision._left] - b[vision._left]) > 1e-8)),
               "R": int(np.count_nonzero(np.abs(a[vision._right] - b[vision._right]) > 1e-8))}
    changed_cover = int(np.count_nonzero(np.abs(a - c) > 1e-8))
    if (min(changed.values()) == 0 or changed_cover == 0 or invalid_eyes_rejected != 2 or
            np.ptp(a) <= 0. or np.any(np.diff(indices) <= 0) or
            not np.array_equal(left_only + right_only, a) or
            np.any(left_only[vision._right]) or np.any(right_only[vision._left]) or
            np.count_nonzero(dense) != np.count_nonzero(a) or not np.array_equal(dense[indices], a) or
            not 0 <= a.min() < a.max() <= vision.drive_max_mv):
        raise AssertionError("clamped optics did not produce identifiable, isolated sparse point drive")
    return {**vision.metadata(), "identity": vision.identity, "preflight_passed": True,
            "clamped_tilt_degrees": [20, -20], "changed_receptors_opposite_tilts": changed,
            "changed_receptors_covered_window": changed_cover, "rejected_per_eye_shape_errors": invalid_eyes_rejected,
            "min_drive_mv": float(a.min()), "max_drive_mv": float(a.max()), "drive_linf_tilt_mv": float(np.max(np.abs(a - b)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a scoped CPU preflight of the hypothesis-level vision adapter")
    parser.add_argument("path_status_csv", type=Path)
    parser.add_argument("body_ids_npy", type=Path)
    args = parser.parse_args()
    print(json.dumps(preflight(args.path_status_csv, args.body_ids_npy), indent=2, allow_nan=False))
