"""Synchronized diagnostic flight recording in a CPU-only geometry renderer.

All craft and body transforms are reread from the current simulator state.
Author mesh silhouettes are approximated by sampled support points. The cabin
spectator view shares the actor's optical window and instrument masks, while
the eye panel only converts the actor's exact linear RGB to display sRGB. Raw
float samples are retained separately. Rendering does not advance either model.
"""

from copy import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cockpit import DT_S
from .diagnostic import rotation
from .grating_attitude import GratingAttitudeOptics
from .pitch_bench import PitchBench
from .plant import _model as rocket_xml


_PANEL = (480, 270)
_SIZE = (2 * _PANEL[0], 2 * _PANEL[1] + 42)
_BG = (13, 19, 26)
_TEXT = (211, 225, 235)
_PAD = (247, 194, 54)
_DIRECTIONS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)])
_CUBE = np.array(list(itertools.product((-1, 1), repeat=3)))
_RING = np.linspace(0.0, 2 * math.pi, 61)
_FONT = ImageFont.load_default()


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _eye_hash(samples):
    return hashlib.sha256(np.ascontiguousarray(samples).tobytes()).hexdigest()


def _display_rgb(linear):
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1 / 2.4) - .055)
    return Image.fromarray(np.rint(255 * srgb).clip(0, 255).astype(np.uint8))


def _validated_eyes(eyes):
    left, right = np.asarray(eyes.left_rgb), np.asarray(eyes.right_rgb)
    if (left.ndim != 3 or left.shape != right.shape or left.shape[-1] != 3 or
            any(image.dtype != np.float32 or not image.size or
                not np.isfinite(image).all() or image.min() < 0 or image.max() > 1
                for image in (left, right))):
        raise ValueError("expected two matched linear-RGB float32 eye images")
    return left, right


class _Camera:
    def __init__(self, origin, target, *, fov=55):
        self.origin = np.asarray(origin, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - self.origin
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.axes = np.stack((right, up, forward))
        self.slope = math.tan(math.radians(fov) / 2)

    def local(self, points):
        return (np.asarray(points) - self.origin) @ self.axes.T

    def screen(self, local, size=_PANEL):
        width, height = size
        focal = height / (2 * self.slope)
        return local[:, :2] / local[:, 2, None] * [focal, -focal] + [width / 2, height / 2]

    def rays(self, size):
        width, height = size
        focal = height / (2 * self.slope)
        x, y = np.meshgrid((np.arange(width) + .5 - width / 2) / focal,
                            -(np.arange(height) + .5 - height / 2) / focal)
        ray = np.stack((x, y, np.ones_like(x)), axis=-1) @ self.axes
        return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def _convex_outline(projected):
    points = sorted(set(map(tuple, np.rint(projected).astype(int).tolist())))
    if len(points) < 3:
        return points

    def half(ordered):
        output = []
        for point in ordered:
            while len(output) >= 2:
                a, b = output[-2:]
                if (b[0] - a[0]) * (point[1] - a[1]) > (b[1] - a[1]) * (point[0] - a[0]):
                    break
                output.pop()
            output.append(point)
        return output[:-1]

    return half(points) + half(reversed(points))


def _primitive_points(kind, size):
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return _CUBE * size
    circle = np.column_stack((np.cos(_RING[::4]), np.sin(_RING[::4])))
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        polygon = circle * size[0]
        return np.concatenate([np.column_stack((polygon, np.full(len(polygon), z)))
                               for z in (size[1], -size[1])])
    directions = _DIRECTIONS / np.linalg.norm(_DIRECTIONS, axis=1, keepdims=True)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return directions * size
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return directions * size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        points = directions * size[0]
        return np.concatenate((points + [0, 0, size[1]], points - [0, 0, size[1]]))
    return None


class _Geometry:
    def __init__(self, model):
        self.shapes = []
        self.colors = np.full((model.ngeom, 3), -1, dtype=np.int16)
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] == 0:
                continue
            material = model.geom_matid[geom]
            rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
            if rgba[3] < .05 or model.geom_rgba[geom, 3] < .05:
                continue
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[start:start + count]
                points = vertices[np.unique(np.argmax(vertices @ _DIRECTIONS.T, axis=0))]
            else:
                points = _primitive_points(kind, model.geom_size[geom])
            if points is None:
                continue
            name = model.geom(geom).name
            color = tuple(int(channel * 170 + 43) for channel in np.clip(rgba[:3], 0., 1.))
            if name == "throttle_pad":
                color = (61, 196, 234)
            if name in {"stick_stem", "stick_handle"}:
                color = (220, 158, 72)
            if name.startswith("foot"):
                color = (167, 176, 180)
            self.shapes.append((geom, points.astype(np.float64), color))
            self.colors[geom] = color

    def world(self, data):
        return [(points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom], color)
                for geom, points, color in self.shapes]


def _draw_geometry(draw, camera, shapes, *, plane_x=math.inf):
    layers = []
    for points, color in shapes:
        local = camera.local(points[points[:, 0] < plane_x])
        visible = local[local[:, 2] > .025]
        if len(visible) < 3:
            continue
        projected = camera.screen(visible)
        if (projected[:, 0].max() < 0 or projected[:, 0].min() >= _PANEL[0] or
                projected[:, 1].max() < 0 or projected[:, 1].min() >= _PANEL[1]):
            continue
        outline = _convex_outline(projected)
        if len(outline) >= 3:
            layers.append((visible[:, 2].mean(), outline, color))
    for _, outline, color in sorted(layers, key=lambda layer: layer[0], reverse=True):
        draw.polygon(outline, fill=color, outline=tuple(max(0, channel - 36) for channel in color))


def _projected(draw, camera, points, color, *, width=1):
    local = camera.local(points)
    if np.all(local[:, 2] > .025):
        draw.line(list(map(tuple, camera.screen(local))), fill=color, width=width)


def _label(draw, position, message, *, fill=_TEXT, background=_BG):
    x, y = position
    width = draw.textlength(message, font=_FONT)
    draw.rectangle((x - 3, y - 2, x + width + 3, y + 13), fill=background)
    draw.text(position, message, font=_FONT, fill=fill)


class _Views:
    def __init__(self, rocket, cockpit, target_xy, optics):
        self.pitch_bench = isinstance(rocket, PitchBench)
        if self.pitch_bench:
            # Evaluate the same rocket geometry at the bench's sampled pose.
            # The display model owns no dynamics or simulation clock.
            self.render_model = mujoco.MjModel.from_xml_string(rocket_xml(rocket.dt))
            self.render_data = mujoco.MjData(self.render_model)
        else:
            self.render_model = rocket.model
            self.render_data = None
        self.rocket_geometry = _Geometry(self.render_model)
        self.cockpit_model = cockpit.model
        self.cockpit_geometry = _Geometry(self.cockpit_model)
        self.target = np.asarray(target_xy, dtype=np.float64)
        if self.target.shape != (2,) or not np.isfinite(self.target).all():
            raise ValueError("target_xy must be two finite ground coordinates")
        self.optics = optics

    def rocket_data(self, rocket, craft):
        if self.render_data is None:
            return rocket.data
        self.render_data.qpos[:3] = craft.position
        self.render_data.qpos[3:] = craft.quaternion
        mujoco.mj_kinematics(self.render_model, self.render_data)
        return self.render_data

    def _outside(self, craft, rocket_data):
        image = Image.new("RGB", _PANEL, (30, 39, 48))
        draw = ImageDraw.Draw(image)
        midpoint = np.r_[self.target / 2, 0.0]
        camera = _Camera(midpoint + [10, -13, 8], midpoint + [0, 0, 2.8], fov=45)
        for line in range(-10, 11, 2):
            _projected(draw, camera, [(line, -10, 0), (line, 10, 0)], (67, 79, 80))
            _projected(draw, camera, [(-10, line, 0), (10, line, 0)], (67, 79, 80))
        for radius in (.68, 1.3):
            pad = np.column_stack((self.target[0] + radius * np.cos(_RING),
                                   self.target[1] + radius * np.sin(_RING), np.zeros_like(_RING)))
            _projected(draw, camera, pad, _PAD, width=2)
        x, y, z = craft.position
        _projected(draw, camera, [(x, y, 0), (x, y, z)], (146, 168, 174))
        _draw_geometry(draw, camera, self.rocket_geometry.world(rocket_data))
        title = "rocket on pitch mount" if self.pitch_bench else "rocket and target"
        _label(draw, (8, 8), "OUTSIDE | " + title)
        _label(draw, (8, 231), f"Pad {self.target[0]:+.1f}, {self.target[1]:+.1f} m   foot clearance {craft.foot_clearance:.3f} m")
        _label(draw, (8, 251), f"vZ {craft.velocity[2]:+.3f} m/s   thrust {craft.thrust:.0f} N   supports {craft.support_mask:04b}")
        return image

    @staticmethod
    def _eyes(left, right):
        image = Image.new("RGB", _PANEL, _BG)
        draw = ImageDraw.Draw(image)
        _label(draw, (8, 8), "ACTOR INPUT | binocular RGB")
        for index, (name, samples) in enumerate((("LEFT", left), ("RIGHT", right))):
            eye = _display_rgb(samples)
            eye.thumbnail((224, 190), Image.Resampling.NEAREST)
            scale = min(224 / eye.width, 190 / eye.height)
            eye = eye.resize((int(eye.width * scale), int(eye.height * scale)), Image.Resampling.NEAREST)
            image.paste(eye, (8 + index * 240, 58))
            _label(draw, (8 + index * 240, 35), name)
        _label(draw, (8, 246), "Display sRGB | original linear RGB in eye archive")
        return image

    @staticmethod
    def _body(body, geometry):
        image = Image.new("RGB", _PANEL, (27, 38, 43))
        draw = ImageDraw.Draw(image)
        center = np.mean([body.thorax.position_mm, body.head.position_mm], axis=0)
        camera = _Camera(center + [2.8, -3.4, 1.65], center + [.85, 0, -.36])
        _draw_geometry(draw, camera, geometry)
        _label(draw, (8, 8), "COCKPIT | actual body and passive controls")
        _label(draw, (8, 209), "Throttle pad", fill=(61, 196, 234))
        _label(draw, (115, 209), "Stick", fill=(238, 174, 87))
        controls = body.controls
        _label(draw, (8, 229), f"Travel {body.throttle_mm:+.3f} mm  throttle {controls.throttle:.2f}")
        _label(draw, (8, 249), f"Pitch {controls.pitch:+.2f}   yaw {controls.yaw:+.2f}   roll {controls.roll:+.2f}")
        return image

    def _shoulder(self, craft, body, geometry, cockpit_data):
        if self.optics.side_attitude_panel:
            return self._side_shoulder(craft, geometry, cockpit_data)
        center = self.optics.center
        anchor = np.asarray(body.thorax.position_mm)
        camera = _Camera(anchor + [-1.2, -.9, .6], center + [1.35, -.2, -.34], fov=62)
        # Reuse the actor's cabin plane and masks with a separate perspective
        # camera origin. The optical actor never consumes this spectator image.
        spectator = copy(self.optics)
        spectator.rays = camera.rays((240, 135))
        pixels = spectator.frame(craft=craft, craft_rotation=rotation(craft.quaternion), target_xy=self.target,
                                 eye_origin_mm=camera.origin, eye_rotation=np.eye(3))
        image = _display_rgb(pixels).resize(_PANEL, Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(image)
        _draw_geometry(draw, camera, geometry, plane_x=center[0] + 1.5)
        _label(draw, (8, 8), "OVER SHOULDER | optical window and panel")
        return image

    def _side_shoulder(self, craft, geometry, cockpit_data):
        center = self.optics.center
        grating = isinstance(self.optics, GratingAttitudeOptics)
        panel_center = self.optics.grating_center_mm if grating else self.optics.side_attitude_center_mm
        intersect = self.optics.grating_intersection if grating else self.optics.side_attitude_intersection
        camera = _Camera(center + [-1.05, .60, .42], panel_center, fov=65)
        spectator = copy(self.optics)
        spectator.rays = camera.rays(_PANEL)
        pixels = spectator.frame(craft=craft, craft_rotation=rotation(craft.quaternion), target_xy=self.target,
                                  eye_origin_mm=camera.origin, eye_rotation=np.eye(3))
        image = _display_rgb(pixels)
        origin = camera.origin - center
        front, front_distance = self.optics.front_intersection(origin, spectator.rays)
        panel, panel_distance = intersect(origin, spectator.rays, front, front_distance)
        panel_rgb = np.asarray(image)[panel]
        if len(panel_rgb):
            # Preserve the shared panel color unless a visible MuJoCo surface
            # lies closer on the very same spectator ray.
            panel_rays = np.ascontiguousarray(spectator.rays[panel]).ravel()
            depth_limit = panel_distance[panel]
            hits = np.empty(len(depth_limit), dtype=np.int32)
            depths = np.empty(len(depth_limit), dtype=np.float64)
            mujoco.mj_multiRay(self.cockpit_model, cockpit_data, camera.origin, panel_rays,
                               None, True, -1, hits, depths, None, len(hits), float(depth_limit.max()))
            colors = self.cockpit_geometry.colors[hits]
            foreground = (hits >= 0) & (depths >= 0) & (depths < depth_limit) & (colors[:, 0] >= 0)
            panel_rgb[foreground] = colors[foreground]
        _draw_geometry(ImageDraw.Draw(image), camera, geometry, plane_x=center[0] + 1.5)
        composed = np.array(image)
        composed[panel] = panel_rgb
        image = Image.fromarray(composed)
        instrument = "moving attitude grating" if grating else "side attitude instrument"
        _label(ImageDraw.Draw(image), (8, 8), "OVER SHOULDER | " + instrument)
        return image

    def compose(self, craft, rocket_data, body, cockpit_data, left, right, label):
        image = Image.new("RGB", _SIZE, _BG)
        geometry = self.cockpit_geometry.world(cockpit_data)
        for panel, origin in ((self._outside(craft, rocket_data), (0, 42)),
                              (self._eyes(left, right), (_PANEL[0], 42)),
                              (self._body(body, geometry), (0, 42 + _PANEL[1])),
                              (self._shoulder(craft, body, geometry, cockpit_data), (_PANEL[0], 42 + _PANEL[1]))):
            image.paste(panel, origin)
        draw = ImageDraw.Draw(image)
        _label(draw, (10, 7), label, fill=(245, 193, 82))
        _label(draw, (10, 23), f"Pre-advance | t={craft.time:.3f} s   vehicle tick {craft.tick}   eye/body tick {body.tick}")
        return image


def _write_sample(path, raw, rocket, cockpit, eyes, views, label):
    craft, body = rocket.state(), cockpit.observe()
    if (eyes.tick != body.tick or abs(body.tick * DT_S - craft.time) > 1e-9 or
            abs(body.time_s - craft.time) > 1e-8):
        raise ValueError("the vehicle, cockpit and binocular exposure must be sampled on the same tick")
    optics = views.optics
    grating = optics.display.state if isinstance(optics, GratingAttitudeOptics) else None
    if grating is not None and grating.time_ms != eyes.tick * (DT_S * 1000):
        raise ValueError("the moving grating and binocular exposure must be sampled on the same tick")
    left, right = _validated_eyes(eyes)
    image = views.compose(craft, views.rocket_data(rocket, craft), body, cockpit.render_data(), left, right, label)
    image.save(path, format="PNG")
    np.savez_compressed(raw, left_rgb=left, right_rgb=right)
    result = {"rocket_tick": craft.tick, "body_tick": body.tick, "eye_tick": eyes.tick,
              "simulation_time_s": craft.time, "label": label,
              "png_sha256": _file_hash(path), "raw_eye_archive_sha256": _file_hash(raw),
              "eye_shape": list(left.shape), "eye_dtype": left.dtype.str,
              "left_rgb_sha256": _eye_hash(left), "right_rgb_sha256": _eye_hash(right)}
    if grating is not None:
        result["attitude_grating"] = {
            "placement": optics.placement,
            "center_mm": optics.grating_center_mm.tolist(),
            "time_ms": grating.time_ms,
            "offset_deg": grating.offset_deg,
            "speed_deg_s": grating.speed_deg_s,
            "start_phase_deg": grating.program.start_phase_deg,
            "polarity": grating.program.polarity,
            "blank": grating.program.blank,
        }
    elif optics.side_attitude_panel:
        result["side_attitude_panel"] = {
            "center_mm": optics.side_attitude_center_mm.tolist(),
            "cockpit_model_identity": cockpit.model_identity,
            "craft_quaternion_wxyz": craft.quaternion,
            "neck_yaw_pitch_rad": body.neck_rad,
        }
    return result


def write_frame_png(path, rocket, cockpit, eyes, *, target_xy, optics, label="DIAGNOSTIC | frame preflight"):
    """Single sample through the video renderer, with a lossless eye sidecar."""
    path = Path(path)
    raw = path.with_suffix(".eyes.npz")
    if path.suffix.lower() != ".png":
        raise ValueError("frame path must end in .png")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = _write_sample(path, raw, rocket, cockpit, eyes, _Views(rocket, cockpit, target_xy, optics), label)
    meta.update({"png": path.name, "raw_eye_archive": raw.name})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


class FlightRecorder:
    def __init__(self, output_dir, *, target_xy, optics, label, fps=25, ffmpeg="ffmpeg"):
        if type(fps) is not int or fps < 1 or not label or "\n" in label:
            raise ValueError("recording needs a positive integer fps and an explicit one-line label")
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "frames").mkdir()
        (self.output / "eyes").mkdir()
        self.target, self.optics, self.label = tuple(target_xy), optics, label
        self.fps, self.ffmpeg = fps, ffmpeg
        self._frames = []
        self._clock = None
        self._views = None
        self._closed = False

    def capture(self, rocket, cockpit, eyes):
        if self._closed:
            raise RuntimeError("recorder is closed")
        tick, dt = rocket.state().tick, rocket.dt
        rocket_source = rocket if isinstance(rocket, PitchBench) else rocket.model
        if self._clock is None:
            stride = round(1 / (dt * self.fps))
            if stride < 1 or not math.isclose(stride * dt * self.fps, 1.0, abs_tol=1e-10):
                raise ValueError("video fps must divide the vehicle clock exactly")
            self._views = _Views(rocket, cockpit, self.target, self.optics)
            self._clock = (tick, dt, stride, rocket_source, cockpit.model)
        start, reference_dt, stride, reference_rocket, cockpit_model = self._clock
        if dt != reference_dt or rocket_source is not reference_rocket or cockpit.model is not cockpit_model:
            raise ValueError("recording switched simulation instances or timestep")
        pts = len(self._frames)
        expected_tick = start + pts * stride
        if pts and self._frames[-1]["rocket_tick"] < tick < expected_tick:
            return None  # Optical refreshes between scheduled video frames.
        if tick != expected_tick:
            raise ValueError(f"missing or repeated capture: expected vehicle tick {expected_tick}, got {tick}")
        png = f"frames/{pts:06d}.png"
        raw = f"eyes/{pts:06d}.npz"
        meta = _write_sample(self.output / png, self.output / raw, rocket, cockpit, eyes, self._views, self.label)
        meta.update({"index": pts, "pts": pts, "pts_time_s": pts / self.fps, "png": png,
                     "raw_eye_archive": raw})
        self._frames.append(meta)
        return meta

    def close(self):
        """Encode and return the synchronized manifest path; captures survive encode failures."""
        manifest = self.output / "manifest.json"
        if self._closed:
            return manifest
        if not self._frames:
            raise RuntimeError("no flight frames were captured")
        value = {"schema": "mukha.simplified-flight.capture.v1", "label": self.label,
                 "vehicle_mode": "pitch_bench" if self._views.pitch_bench else "free_flight",
                 "phase": "pre_advance_at_eye_exposure", "fps": self.fps,
                 "pts_time_base": [1, self.fps], "vehicle_timestep_s": self._clock[1],
                 "vehicle_ticks_per_frame": self._clock[2], "target_xy_m": self.target,
                 "frame_size_px": list(_SIZE), "frames": self._frames, "video": None}

        def publish():
            pending = manifest.with_suffix(".json.pending")
            pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            pending.replace(manifest)

        publish()
        staged = self.output / "flight.pending.mp4"
        command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(self.fps),
                   "-start_number", "0", "-i", str(self.output / "frames/%06d.png"),
                   "-frames:v", str(len(self._frames)), "-an", "-c:v", "libx264", "-preset", "fast",
                   "-pix_fmt", "yuv420p", "-threads", "1", "-bf", "0",
                   "-video_track_timescale", str(self.fps), "-map_metadata", "-1",
                   "-movflags", "+faststart", str(staged)]
        subprocess.run(command, check=True)
        if shutil.which("ffprobe"):
            output = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                              "-show_frames", "-show_streams",
                                              "-show_entries", "stream=time_base:frame=pts",
                                              "-of", "json", str(staged)], text=True)
            stream = json.loads(output)
            if (stream["streams"][0]["time_base"] != f"1/{self.fps}" or
                    [int(frame["pts"]) for frame in stream["frames"]] != list(range(len(self._frames)))):
                raise RuntimeError("encoded MP4 timestamps differ from the simulation frame map")
        video = self.output / "flight.mp4"
        staged.replace(video)
        value["video"] = {"path": video.name, "sha256": _file_hash(video)}
        publish()
        self._closed = True
        return manifest
