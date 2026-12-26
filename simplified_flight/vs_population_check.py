"""Test a projected population model with pinned MaleCNS convergence onto VS 10112."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter
from scipy.sparse import coo_matrix

from .flight_vision import BODY_IDS_SHA256, PATH_STATUS_SHA256, _EyeSampler, _angles_deg, _receptors
from .optics import CockpitOptics
from .t5_vs_grating_check import PHASES, SHAPE, frames


CENSUS_SHA = 'b7d685f9169c03f899e509eb365fa08f22893b40f9d6b74554d0e2829b9ef001'
GRAPH_ID = '9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad'
TAUS_MS = (20., 50., 80.)
RATIOS = (1., 4., 8., 16., 32.)
V_FLOOR = .05
FIXED_RATIO = 8.
V_EXC, V_INH = 52., -20.
BASELINE_MS = 1000


def projection(table, body_ids):
    rows = _receptors(table, body_ids)
    hexes = sorted({(h1, h2) for _, _, side, h1, h2 in rows if side == 'R'})
    rays = _angles_deg(np.asarray(hexes), -1.)
    return {'r16_table_sha256': PATH_STATUS_SHA256, 'body_ids_sha256': BODY_IDS_SHA256,
            'right_hexes': hexes, 'rays_deg': rays.tolist()}


def lag(x, tau):
    decay = math.exp(-1. / tau)
    return lfilter([1 - decay], [1., -decay], x, axis=0)


def population(census, hexes):
    meta = census['motion_body_column_support']
    bodies = {b: i for i, b in enumerate(meta)}
    index = {tuple(h): i for i, h in enumerate(hexes)}
    pairs, rows, columns, values = {}, [], [], []
    for body, cell in meta.items():
        if cell['side'] != 'R' or cell['subtype'] not in {'T4c', 'T4d', 'T5c', 'T5d'}:
            raise ValueError(f'unexpected visual body {body}')
        supports = {tuple(h[1:]) for h in cell['same_hex_retina_chain'] if h[0] == 'R'}
        if not supports.issubset(index):
            raise ValueError('the right-eye census and sampler use different columns')
        # Axial directions with upward component and at most half a lattice
        # unit of lateral offset. The two-row route has exactly zero offset.
        choices = [(index[x, y], index[x + dx, y + dy])
                   for x, y in sorted(supports) for dx, dy in ((0, 1), (1, 1), (1, 2))
                   if (x + dx, y + dy) in supports]
        if choices:
            for pair in choices:
                key = (cell['subtype'][1] == '4', *pair)
                col = pairs.setdefault(key, len(pairs))
                rows.append(bodies[body])
                columns.append(col)
                values.append(1 / len(choices))
    eye_to_motion = coo_matrix((values, (rows, columns)), shape=(len(bodies), len(pairs))).tocsr()
    supported = np.asarray(eye_to_motion.sum(axis=1)).ravel() > 0
    direction = np.array([1 if x['subtype'].endswith('c') else -1 for x in meta.values()])
    vs = census['vs']
    direct = vs['t4d_edges'] + vs['t5d_edges']
    direct_count = sum(v[2] for v in direct)
    exc = np.zeros(len(bodies))
    for pre, _, count in direct:
        exc[bodies[str(pre)]] = count / direct_count
    lpi_contacts = []
    receivers, sources, weights = [], [], []
    total = {'T4c': 0, 'T5c': 0}
    active = dict(total)
    for j, (body, _, weight) in enumerate(vs['lpi34_edges']):
        lpi_contacts.append(weight / direct_count)
        edges = census['lpi34_onto_vs']['input_rows_by_body'][str(body)]['typed_edges']
        denominator = sum(v[2] for ev in edges.values() for v in ev)
        for family, group in edges.items():
            for source, _, count in group:
                i = bodies[str(source)]
                receivers.append(j)
                sources.append(i)
                weights.append(count / denominator)
                total[family] += count
                active[family] += int(supported[i]) * count
    convergence = coo_matrix((weights, (receivers, sources)),
                             shape=(len(lpi_contacts), len(bodies))).tocsr()
    coverage = {family: {'census_bodies': sum(x['subtype'] == family for x in meta.values()),
                         'paired_bodies': int(sum(s and x['subtype'] == family for s, x in zip(supported, meta.values())))}
                for family in ('T4c', 'T5c', 'T4d', 'T5d')}
    return (np.asarray(list(pairs), dtype=np.intp), eye_to_motion, direction, exc, convergence,
            np.asarray(lpi_contacts),
            {'by_type': coverage, 'direct_census_contacts': direct_count,
             'direct_supported_contact_fraction': float(exc[supported].sum()),
             'c_to_lpi_census_contacts': total, 'c_to_lpi_supported_contacts': active,
             'retinal_pairs_by_polarity': len(pairs), 'lpi_receivers': len(lpi_contacts),
             'lpi_receivers_with_paired_input': int(np.count_nonzero(convergence @ supported.astype(float)))})


def drives(pixels, p, tau, *, reflect=False):
    pairs, scatter, direction, exc, converge, lpi, _ = p
    x = np.concatenate((np.maximum(-pixels, 0), np.maximum(pixels, 0)), axis=1)
    fast = np.vstack((np.zeros_like(x[0]), x[:-1]))
    slow = lag(fast, tau)
    on, lower, upper = pairs.T
    lower, upper = lower + on * pixels.shape[1], upper + on * pixels.shape[1]
    product = slow[:, lower] * fast[:, upper] - slow[:, upper] * fast[:, lower]
    if reflect:
        product *= -1.
    activity = np.maximum((scatter @ product.T).T * direction, 0.)
    return lag(activity @ exc, 4.), lag(lag((converge @ activity.T).T, 10.) @ lpi, 4.)


def vs_voltage(e, i, ratio):
    total = 1. + e + ratio * i
    target = (V_EXC * e + V_INH * ratio * i) / total
    decay = np.exp(-total / 20.)
    output = np.empty_like(target)
    voltage = 0.
    for t, (equilibrium, a) in enumerate(zip(target, decay)):
        voltage = equilibrium + (voltage - equilibrium) * a
        output[t] = voltage
    return output


def grating_arms(rays, phase):
    for name, ss in frames(rays, phase).items():
        yield name, np.concatenate((np.repeat(ss[:1], BASELINE_MS, axis=0), ss))


def cockpit_arms(rays):
    optics = CockpitOptics((0., 0., 0.))
    sample = _EyeSampler(rays, SHAPE)
    craft = SimpleNamespace(position=(0., 0., 4.), foot_clearance=2.76, velocity=(0., 0., 0.))

    def sample_pitch(value):
        c, s = math.cos(value), math.sin(value)
        rotation = np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
        image = optics.frame(craft=craft, craft_rotation=rotation, target_xy=(5., 3.),
                             eye_origin_mm=(0., -.2, -.05), eye_rotation=np.eye(3))
        return 1. - 2. * sample.sample(image)

    start = np.repeat(sample_pitch(0.)[None, :], BASELINE_MS, axis=0)
    # Positive pitch about +Y tilts the nose down and moves the outside
    # horizon up in the fixed camera. Panel pixels are rendered by optics.
    for name, sign in (('up', 1.), ('down', -1.), ('held', 0.)):
        scan = np.asarray([sample_pitch(math.radians(sign * .15 * t)) for t in range(120)])
        yield name, np.concatenate((start, np.repeat(scan, 5, axis=0)))


def assess(rays, p, stimulus, seeds, arrays):
    results = {}
    for tau in TAUS_MS:
        measurements = []
        bounds = []
        for seed in seeds:
            rgb = dict(stimulus(rays, seed))
            arms = {name: drives(pixels, p, tau) for name, pixels in rgb.items()}
            baseline = arms['held']
            if max(np.max(np.abs(v[BASELINE_MS:])) for v in baseline) > 1e-8:
                raise AssertionError('the stationary image yielded an unadapted motion response')
            for name in ('up', 'down'):
                e, i = arms[name]
                if np.max(e + i) < 1e-6:
                    raise AssertionError('the stimulus failed to excite either branch')
                sign = -1 if name == 'up' else 1
                window = {'early': slice(BASELINE_MS + 50, BASELINE_MS + 100),
                          'whole': slice(BASELINE_MS, None)}
                curves = {g: vs_voltage(e, i, g) - vs_voltage(*baseline, g) for g in RATIOS}
                linear_exc = V_EXC * lag(e - baseline[0], 20.)
                linear_inh = -V_INH * lag(i - baseline[1], 20.)
                means = {label: {
                    'amplitude_mV_by_ratio': {str(g): float(v[w].mean()) for g, v in curves.items()},
                    'linear_amplitude_mV_per_exc_gain': float(linear_exc[w].mean()),
                    'linear_amplitude_mV_per_inh_gain': float(linear_inh[w].mean()),
                } for label, w in window.items()}
                a, b = (means['whole'][k] for k in ('linear_amplitude_mV_per_exc_gain',
                                                    'linear_amplitude_mV_per_inh_gain'))
                bounds.append((sign, a, b))
                measurements.append({'seed': seed, 'direction': name, 'expected_sign': sign, 'windows': means})
                if tau == 50.:
                    key = f'{seed}_{name}'
                    arrays.update({f'{key}_excitatory': e, f'{key}_inhibitory': i, f'{key}_voltage': curves[FIXED_RATIO]})
        # Intersect exact scalar half-spaces for the small-signal whole-window sign.
        lo, hi = 0., math.inf
        for sign, a, b in bounds:
            z = sign * b
            if abs(z) < 1e-13:
                if sign * a <= 1e-13:
                    hi = -1.
            elif z > 0.:
                hi = min(hi, sign * a / z)
            else:
                lo = max(lo, sign * a / z)
        results[str(tau)] = {
            'whole_window_linear_ratio_interval': [lo, hi if math.isfinite(hi) else None] if hi > lo else None,
            'passes_all_whole_at_ratios': [g for g in RATIOS if all(
                row['expected_sign'] * row['windows']['whole']['amplitude_mV_by_ratio'][str(g)] >= V_FLOOR
                for row in measurements)],
            'measurements': measurements,
        }
    return results


def prepare_population(census, projection):
    if (census['graph']['id'] != GRAPH_ID or census['vs']['body'] != 10112 or
            projection['r16_table_sha256'] != PATH_STATUS_SHA256 or projection['body_ids_sha256'] != BODY_IDS_SHA256):
        raise ValueError('wrong graph, receiver or retinal projection')
    rays = np.asarray(projection['rays_deg'])
    if rays.shape != (len(projection['right_hexes']), 2) or not np.isfinite(rays).all():
        raise ValueError('invalid retinal rays')
    if not np.allclose(rays, _angles_deg(np.asarray(projection['right_hexes']), -1.), rtol=0., atol=1e-12):
        raise ValueError('the packed right-eye rays do not match the established retinal geometry')
    p = population(census, projection['right_hexes'])
    if p[-1]['lpi_receivers'] != 39 or p[-1]['lpi_receivers_with_paired_input'] < 20:
        raise AssertionError('the exact fitted receiver rows have insufficient support')
    return rays, p


def check(rays, p):
    pixels = dict(grating_arms(rays, 0.))['up']
    e, i = drives(pixels, p, 50., reflect=False)
    mirror_e, mirror_i = drives(pixels, p, 50., reflect=True)
    common = np.broadcast_to(pixels[:, :1], pixels.shape)
    common_basis = drives(common, p, 50.)
    gray_basis = drives(np.zeros_like(pixels), p, 50.)
    if any(np.any(x) for x in (*common_basis, *gray_basis)) or np.array_equal(e, mirror_e):
        raise AssertionError('common-mode or reflection control did not challenge the motion detector')
    arrays = {}
    grating = assess(rays, p, grating_arms, PHASES, arrays)
    cockpit = assess(rays, p, lambda r, _: cockpit_arms(r), ('cockpit',), arrays)
    result = {'schema': 'mukha.vs-vertical-population-check.v1', 'graph_sha256': GRAPH_ID,
              'census_sha256': CENSUS_SHA, 'receiver_body': 10112,
              'scope': 'projected open-loop detector with actual downstream CSR pairs',
              'biological_acceptance': False, 'detector_lag_ms': TAUS_MS, 'engineering_ratios': RATIOS,
              'fixed_ratio_for_traces': FIXED_RATIO, 'sign_floor_mV': V_FLOOR, 'coverage': p[-1],
              'controls': {'zero_gray_and_common_mode': True, 'reflection_drive_linf': [
                  float(np.max(np.abs(e - mirror_e))), float(np.max(np.abs(i - mirror_i)))]},
              'grating': grating, 'clamped_cockpit': cockpit}
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('population', 'projection', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    raw = args.population.read_bytes()
    if sha256(raw).hexdigest() != CENSUS_SHA:
        raise ValueError('wrong census bytes')
    rays, p = prepare_population(json.loads(raw), json.loads(args.projection.read_bytes()))
    if args.preflight:
        print(json.dumps(p[-1], allow_nan=False))
        return
    result, arrays = check(rays, p)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'vs_population_traces.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with (args.out / 'vs_population_result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
