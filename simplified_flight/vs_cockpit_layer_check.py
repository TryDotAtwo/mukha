"""Separate the window and panel in the existing open-loop pitch assay."""

import argparse
import ast
from base64 import b64decode
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import vs_population_check as vs
from .flight_vision import _EyeSampler
from .optics import CockpitOptics


class StationaryWindow(CockpitOptics):
    @staticmethod
    def _outside(craft, craft_rotation, origin_mm, rays, target_xy):
        return CockpitOptics._outside(craft, np.eye(3), origin_mm, rays, target_xy)


def layer_arms(rays):
    optics = CockpitOptics((0., 0., 0.))
    fixed = StationaryWindow((0., 0., 0.))
    sample = _EyeSampler(rays, vs.SHAPE)
    craft = SimpleNamespace(position=(0., 0., 4.), foot_clearance=2.76, velocity=(0., 0., 0.))
    geometry = dict(craft=craft, target_xy=(5., 3.), eye_origin_mm=(0., -.2, -.05),
                    eye_rotation=np.eye(3))
    neutral = optics.frame(craft_rotation=np.eye(3), **geometry)
    if not np.array_equal(neutral, fixed.frame(craft_rotation=np.eye(3), **geometry)):
        raise AssertionError('the window control changed the neutral scene')
    start = np.repeat((1. - 2. * sample.sample(neutral))[None, :], vs.BASELINE_MS, axis=0)
    arms = {layer: {} for layer in ('full', 'window', 'panel')}
    for name, sign in (('up', 1.), ('down', -1.), ('held', 0.)):
        scans = {layer: [] for layer in arms}
        for tick in range(120):
            angle = math.radians(sign * .15 * tick)
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
            full = optics.frame(craft_rotation=rotation, **geometry)
            panel = fixed.frame(craft_rotation=rotation, **geometry)
            window = np.where(np.any(full != panel, axis=-1)[..., None], full, neutral)
            for layer, image in (('full', full), ('window', window), ('panel', panel)):
                scans[layer].append(1. - 2. * sample.sample(image))
        for layer in arms:
            arms[layer][name] = np.concatenate((start, np.repeat(scans[layer], 5, axis=0)))
    for name in arms['full']:
        combined = arms['panel'][name] + arms['window'][name] - arms['full']['held']
        if not np.allclose(arms['full'][name], combined, rtol=0., atol=1e-14):
            raise AssertionError(f'isolated changes did not reconstruct the combined pixels: {name}')
    return arms


def check(bundle, parent):
    worker = bundle.read_bytes()
    receipt = json.loads((parent / 'vs_population_receipt.json').read_bytes())
    if receipt['job'] != 'trydotatwo/mukha-vs-population-cpu-20261130':
        raise ValueError('unexpected parent job')
    if sha256(worker).hexdigest() != receipt['worker_sha256']:
        raise ValueError('unexpected parent worker bytes')
    files = json.loads(gzip.decompress(b64decode(ast.literal_eval(ast.parse(worker).body[0].value))))
    file_bytes = {name: b64decode(encoded, validate=True) for name, (_, encoded) in files.items()}
    if {name: sha256(raw).hexdigest() for name, raw in file_bytes.items()} != receipt['inputs']:
        raise ValueError('the packaged input bytes fail the worker receipt')
    for name in ('vs_population_result.json', 'vs_population_traces.npz'):
        if sha256((parent / name).read_bytes()).hexdigest() != receipt['outputs'][name]:
            raise ValueError(f'the parent artifact failed its receipt: {name}')
    for name in ('flight_vision.py', 'optics.py', 'vs_population_check.py', 't5_vs_grating_check.py'):
        if Path(__file__).with_name(name).read_bytes() != file_bytes['simplified_flight/' + name]:
            raise ValueError(f'local source diverged from the parent: {name}')
    graph = file_bytes['remote_work/vs_visual_population_20261130.json']
    if sha256(graph).hexdigest() != vs.CENSUS_SHA:
        raise ValueError('unexpected graph slice')
    rays, population = vs.prepare_population(json.loads(graph), json.loads(
        file_bytes['remote_work/vs_population_projection.json']))
    pixels = layer_arms(rays)
    if any(not np.array_equal(pixels['full'][name], image) for name, image in vs.cockpit_arms(rays)):
        raise AssertionError('the full scene does not reproduce the parent stimulus')
    fixed_metrics, max_parent_delta = {}, 0.
    with np.load(parent / 'vs_population_traces.npz', allow_pickle=False) as reference:
        for layer, stimuli in pixels.items():
            fixed_metrics[layer] = {
                'population_result': vs.assess(rays, population, lambda _r, _s: stimuli.items(), (layer,), {}),
                'whole_rms_contrast_vs_held': {},
            }
            for direction in ('up', 'down'):
                e, i = vs.drives(stimuli[direction], population, 50.)
                v = vs.vs_voltage(e, i, vs.FIXED_RATIO)
                offset = stimuli[direction][vs.BASELINE_MS:] - stimuli['held'][vs.BASELINE_MS:]
                fixed_metrics[layer]['whole_rms_contrast_vs_held'][direction] = float(np.sqrt(np.mean(offset**2)))
                if layer == 'full':
                    for suffix, array in (('excitatory', e), ('inhibitory', i), ('voltage', v)):
                        max_parent_delta = max(max_parent_delta, float(np.max(np.abs(
                            array - reference[f'cockpit_{direction}_{suffix}']))))
    if max_parent_delta > 1e-10:
        raise AssertionError(f'parent reproduction differed by {max_parent_delta}')
    return {'schema': 'mukha.vs-cockpit-layer-check.v1', 'parent_worker_sha256': receipt['worker_sha256'],
            'parent_outputs': receipt['outputs'], 'parent_reproduction_linf': max_parent_delta,
            'graph_sha256': vs.GRAPH_ID, 'vs_body_id': 10112, 'fixed_ratio': vs.FIXED_RATIO,
            'pitch_test_duration_ms': 600, 'scope': 'open_loop_physical_pixels', 'layers': fixed_metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'parent', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.bundle, args.parent)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
