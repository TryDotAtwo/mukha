"""Test vertical motion in the pinned local CT1/T5 slice on a virtual screen."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .flight_vision import _EyeSampler


INPUT_SHA = 'a104964492899b9157b63a8d2c76e18da266446a65ecf62bdac0da44a9d9d910'
T5 = ('117828', '126817')
DT_MS = 1.
REST_MV = -55.
FAMILY_FILTERS = {'Tm1': (12., 55., .65), 'Tm9': (28., 1., 0.),
                  'Tm2': (10., 1., 0.), 'Tm4': (16., 1., 0.)}
CT1_LENGTHS_UM = (2., 5., 10.)
CT1_TAU_MS = (5., 20., 60.)
INHIBITORY_CONDUCTANCE = (.05, .15, .45)
PREFERRED = {'117828': 'up', '126817': 'down'}
MIN_SELECTIVITY = .05
MIN_PEAK_MV = 1e-4


def lowpass(values, tau_ms):
    decay = np.exp(-DT_MS / tau_ms)
    return lfilter([1 - decay], [1, -decay], values, axis=0)


def screen(rays):
    """Same sampled frames in opposite order, with common gray before and after."""
    shape = (96, 192, 3)
    sample = _EyeSampler(rays, shape)
    pixel_deg = 180 / shape[0]
    latitude = 90 - (np.arange(shape[0]) + .5) * pixel_deg
    fields = []
    for center in -32. + np.arange(521) * .05:
        dark = np.clip((2. + pixel_deg / 2 - np.abs(latitude - center)) / pixel_deg, 0., 1.)
        frame = np.broadcast_to((.5 * (1. - dark)).astype(np.float32)[:, None, None], shape)
        fields.append(1. - 2. * sample.sample(frame))
    scan = np.asarray(fields)
    gray = np.zeros((200, len(rays)))
    return {'up': np.concatenate((gray, scan, gray)),
            'down': np.concatenate((gray, scan[::-1], gray))}


def source_traces(contrast, families):
    """Engineering filter family. Half-wave release carries a dark response only."""
    result = np.empty_like(contrast)
    for family, (fast, slow, mix) in FAMILY_FILTERS.items():
        use = families == family
        result[:, use] = np.maximum(lowpass(contrast[:, use], fast)
                                    - mix * lowpass(contrast[:, use], slow), 0.)
    return result


def wiring(data, target, source_index):
    exc = np.zeros(len(source_index))
    direct = data['direct'][target]
    for pair in direct:
        exc[source_index[str(pair['body'])]] += pair['contacts']
    exc /= exc.sum()

    sites = list(data['sites'][target].values())
    source = np.array([[source_index[str(p['body'])] for p in site] for site in sites])
    distance = np.array([[p['length_um'] if p['length_um'] is not None else np.inf
                          for p in site] for site in sites])
    return exc, source, distance


def drivers(traces, exc, contact_sources, distance, length_um, tau_ms):
    local_input = (traces[:, contact_sources] * np.exp(-distance / length_um)).sum(axis=(1, 2))
    local_input /= contact_sources.size
    excitatory = lowpass(traces @ exc, 4.)
    return .07 * excitatory, lowpass(local_input, tau_ms)


def voltage(exc, ct1, inhibition):
    """Exact frozen-conductance membrane integration for each 1-ms interval."""
    total = 1. + exc + inhibition * ct1
    equilibrium = (REST_MV - 80. * inhibition * ct1) / total
    decay = np.exp(-total * DT_MS / 20.)
    v = REST_MV
    signal = np.empty_like(exc)
    for tick, (a, z) in enumerate(zip(decay, equilibrium)):
        v = z + (v - z) * a
        signal[tick] = v - REST_MV
    return signal


def metrics(traces, preferred, *, dt_ms=DT_MS):
    opposite = 'down' if preferred == 'up' else 'up'
    peak = {k: float(max(v.max(), 0.)) for k, v in traces.items()}
    p, n = peak[preferred], peak[opposite]
    index = (p - n) / (p + n) if p + n else 0.
    area = {k: float(np.maximum(v, 0.).sum() * dt_ms) for k, v in traces.items()}
    return {'peak_mV': peak, 'positive_area_mV_ms': area, 'pd_nd_peak_index': index,
            'passes_direction': p >= MIN_PEAK_MV and index >= MIN_SELECTIVITY}


def run(data):
    sources = data['sources']
    source_index = {body: i for i, body in enumerate(sources)}
    mapped = np.array([v['ray_deg'] is not None for v in sources.values()])
    families = np.array([s['family'] for s in sources.values()])
    rays = np.asarray([v['ray_deg'] for v in sources.values() if v['ray_deg'] is not None])
    opt = screen(rays)
    if (np.max(np.abs(opt['up'].sum(axis=0) - opt['down'].sum(axis=0))) > 1e-10
            or np.max(np.abs(opt['up'] - opt['down'])) < .5):
        raise AssertionError('motion frames did not encode a reversed, equal-exposure scan')
    contrast = {key: np.zeros((len(image), len(sources))) for key, image in opt.items()}
    collapsed = {key: np.zeros_like(contrast[key]) for key in opt}
    reference = screen(np.array([[-9., -19.]]))
    common = .5 * (reference['up'] + reference['down'])
    for key, image in opt.items():
        contrast[key][:, mapped] = image
        # Spatially uniform modulation on the enrolled columns has no order cue.
        collapsed[key][:, mapped] = common
    traces = {k: source_traces(u, families) for k, u in contrast.items()}
    no_offset = {k: source_traces(u, families) for k, u in collapsed.items()}
    arrays = {f'contrast_{k}': v for k, v in contrast.items()}
    arrays.update({f'tm_{k}': v for k, v in traces.items()})
    profiles, controls = [], {}
    for target in T5:
        exc, source, distance = wiring(data, target, source_index)
        tau0, length0, g0 = 20., 5., .15
        col = {k: voltage(*drivers(v, exc, source, distance, length0, tau0), g0)
               for k, v in no_offset.items()}
        max_collapsed = float(np.max(np.abs(col['up'] - col['down'])))
        if max_collapsed > 1e-10:
            raise AssertionError('coincident ray control contains a directional difference')
        controls[target] = {'coincident_ray_max_mV': max_collapsed,
                            'mapped_direct_contact_fraction': float(exc[mapped].sum()),
                            'unmapped_ct1_candidates': int((~mapped[source]).sum())}
        for length in CT1_LENGTHS_UM:
            for tau in CT1_TAU_MS:
                paths = {k: drivers(v, exc, source, distance, length, tau) for k, v in traces.items()}
                if not all((e.max() > 1e-4 and i.max() > 1e-4) for e, i in paths.values()):
                    raise AssertionError('a motion output or its CT1 intervention is not challenged')
                off_traces = {k: voltage(e, i, 0.) for k, (e, i) in paths.items()}
                removed = metrics(off_traces, PREFERRED[target])
                for g in INHIBITORY_CONDUCTANCE:
                    on_traces = {k: voltage(e, i, g) for k, (e, i) in paths.items()}
                    weak = {k: voltage(e, i, g / 2) for k, (e, i) in paths.items()}
                    on, half = (metrics(v, PREFERRED[target]) for v in (on_traces, weak))
                    nd = 'down' if PREFERRED[target] == 'up' else 'up'
                    nd_disinhibition = removed['peak_mV'][nd] - on['peak_mV'][nd]
                    profiles.append({'target': int(target), 'length_um': length, 'ct1_tau_ms': tau,
                                     'conductance_over_leak': g, 'active': on, 'half_ct1': half,
                                     'no_ct1': removed, 'nd_disinhibition_mV': nd_disinhibition})
                    if (length, tau, g) == (length0, tau0, g0):
                        for label, group in (('active', on_traces), ('half_ct1', weak), ('no_ct1', off_traces)):
                            arrays.update({f'v_{target}_{label}_{k}': v for k, v in group.items()})
    success = {t: sum(r['active']['passes_direction'] for r in profiles if r['target'] == int(t)) for t in T5}
    result = {'schema': 'mukha.t5-local-ct1-motion.v1', 'graph_sha256': data['graph_sha256'],
              'input_sha256': INPUT_SHA, 'scope': 'open-loop local circuit with effective somatic TM filters',
              'biological_acceptance': False, 'profiles_per_t5': len(profiles) // len(T5),
              'passing_profiles': success, 'same_profile_both_directions': sum(
                  a['active']['passes_direction'] and b['active']['passes_direction']
                  for a, b in zip(profiles[:len(profiles)//2], profiles[len(profiles)//2:])),
              'source_order': list(sources), 'rate_hz': 1000 / DT_MS, 'speed_deg_per_s': 50.,
              'screen_stripe_width_deg': 4., 'source_filters_ms': FAMILY_FILTERS,
              'minimum_peak_mv': MIN_PEAK_MV, 'minimum_selectivity': MIN_SELECTIVITY,
              'controls': controls, 'profiles': profiles}
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slice', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.slice.read_bytes()
    if sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError('expected the pinned anatomical slice and eye geometry')
    result, arrays = run(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'ct1_motion_traces.npz').open('xb') as output:
        np.savez_compressed(output, **arrays)
    with (args.out / 'ct1_motion_result.json').open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
