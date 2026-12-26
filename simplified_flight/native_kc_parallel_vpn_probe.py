"""Distinguish modeled whole-eye recruitment from direct VPN-to-KC delivery."""

import argparse
from collections import Counter
from contextlib import closing
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision, _pinned_bytes
from .l3_spectral_capture import SENSITIVITY_SHA
from .native_r8_ame12_probe import GATE, resolve
from .resident_ort_pilot import AdaptedFlightVision, GradedProjection, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES, compact_indices
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy


VPN = {12294: 'aMe20', 12295: 'aMe20', 11322: 'MeVP36', 11773: 'MeVP36',
       12544: 'MeVP41', 13285: 'MeVP41'}
RELAY_TYPES = ('Tm5a', 'Tm29', 'Dm8a', 'Dm8b', 'MeVP2')
OPSINS = {'R1-R6': 'rh1', 'R7p': 'rh3', 'R7y': 'rh4', 'R8p': 'rh5', 'R8y': 'rh6'}
MONO_LIGHT = {468: 1., 520: (8.58 * 520) / (19.4 * 468)}
ON, OFF, STOP, DIRECT_END = 500, 10500, 10600, 570
EPS = 2e-9
SOURCE_KICK_MV = 8.


class UniformFlash:
    def __init__(self, retina, sensitivity):
        self.retina = retina
        raw = _pinned_bytes(sensitivity, SENSITIVITY_SHA)
        data = np.genfromtxt(BytesIO(raw), delimiter=',', names=True)
        self.catches = {}
        for wavelength in MONO_LIGHT:
            self.catches[wavelength] = {}
            for family, opsin in OPSINS.items():
                sensitivity = np.maximum(data[opsin], 0.)
                self.catches[wavelength][family] = float(np.interp(
                    wavelength, data['wls'], sensitivity / sensitivity.max()))
        self.gray = np.full((96, 192, 3), .2, dtype=np.float32)
        self.gray.setflags(write=False)

    def frame(self, tick, wavelength):
        field = np.full((*self.gray.shape[:2], 1), MONO_LIGHT.get(wavelength, 0.), dtype=np.float32)
        field.setflags(write=False)
        return EyeFrame(tick, self.gray, self.gray, field, field)

    def drive(self, eyes, wavelength):
        if wavelength not in {None, *MONO_LIGHT}:
            raise ValueError('unsupported spectral band')
        weights = []
        flash_shape = (*self.gray.shape[:2], 1)
        for field in (eyes.left_spectral, eyes.right_spectral):
            if field is None or field.shape != flash_shape or field.dtype != np.float32:
                raise ValueError('expected monochromatic left and right eye images')
        for _, side, kind in self.retina:
            field = eyes.left_spectral if side == 'L' else eyes.right_spectral
            level = float(field[0, 0, 0])
            if not 0. <= level <= 1.:
                raise ValueError('eye flux outside the diagnostic range')
            capture = self.catches[wavelength][kind] if wavelength is not None else 0.
            weights.append(level * capture * (.025 if kind == 'R1-R6' else .02))
        return np.asarray(weights, dtype=np.float64)


def collect(circuit, observe, stop, schedule):
    output = {name: np.empty((stop - circuit.tick, len(observe)), dtype=dtype)
              for name, dtype in (('spikes', np.uint8), ('point_voltage', np.float64),
                                  ('point_synapse', np.float64))}
    start = circuit.tick
    drive = np.zeros((32, len(circuit.body_ids)))
    for boundary, indices, values in schedule:
        drive.fill(0.)
        drive[:, indices] = values
        while circuit.tick < boundary:
            before = circuit.tick
            length = min(len(drive), boundary - before)
            trace = circuit.advance(before, drive[:length], induction=0, observe_nodes=observe)
            for name in trace:
                output[name][before - start:before - start + length] = trace[name]
    if circuit.tick != stop:
        raise RuntimeError('experiment schedule did not end at its declared tick')
    return output


def direct_contract(dark, direct, at, kc, contacts, delay):
    expected_g = .02 * contacts.sum(axis=1)
    emit = ON + 1
    arrive = emit + delay
    delta_g = direct['point_synapse'][:, at] - dark['point_synapse'][:len(direct['spikes']), at]
    delta_v = direct['point_voltage'][:, at] - dark['point_voltage'][:len(direct['spikes']), at]
    first_spikes = {body: (ON + np.flatnonzero(direct['spikes'][:, column])).tolist()
                    for column, body in enumerate(VPN)}
    rec_c = (math.exp(-.1 / 20.) - math.exp(-.1 / 5.)) * 5. / 15.
    if not 0 < (expected_g > 0).sum() < len(kc):
        raise ValueError('need connected and disconnected KCγd in the diagnostic')
    i = arrive - ON
    residual_g = float(np.max(np.abs(delta_g[i] - expected_g)))
    residual_v = float(np.max(np.abs(delta_v[i + 1] - rec_c * expected_g)))
    early_g = float(np.max(np.abs(delta_g[:i])))
    early_v = float(np.max(np.abs(delta_v[:i + 1])))
    passed = (all(ticks == [emit] for ticks in first_spikes.values())
              and not dark['spikes'][:i + 1, :len(VPN)].any()
              and max(residual_g, residual_v, early_g, early_v) <= EPS)
    return {'passed': passed, 'expected_arrival_tick': arrive, 'first_voltage_tick': arrive + 1,
            'recorded_vpn_spikes': first_spikes, 'connected_kc': int((expected_g > 0).sum()),
            'matched_unconnected_kc': int((expected_g == 0).sum()), 'max_expected_initial_g': float(expected_g.max()),
            'max_initial_g_residual': residual_g, 'max_initial_v_residual_mv': residual_v,
            'max_early_g_difference': early_g, 'max_early_v_difference_mv': early_v,
            'max_observed_kc_delta_mv': float(delta_v.max())}


def response(trace, dark, cols, bodies):
    v = trace['point_voltage'][:, cols] - dark['point_voltage'][:, cols]
    g = trace['point_synapse'][:, cols] - dark['point_synapse'][:, cols]
    spike_count = trace['spikes'][:, cols].sum(axis=0)
    dark_spikes = dark['spikes'][:, cols].sum(axis=0)
    return {'observed_cells': len(bodies), 'cells_with_spikes': int(np.count_nonzero(spike_count)),
            'spikes': int(spike_count.sum()), 'dark_spikes': int(dark_spikes.sum()),
            'max_positive_delta_mv': float(v.max()), 'max_negative_delta_mv': float(v.min()),
            'max_abs_delta_g': float(np.max(np.abs(g))),
            'per_body': {body: {'spikes': int(n), 'dark_spikes': int(nd), 'max_delta_mv': float(vp),
                                'min_delta_mv': float(vn), 'max_abs_delta_g': float(gp)}
                         for body, n, nd, vp, vn, gp in zip(bodies, spike_count, dark_spikes,
                                                           v.max(axis=0), v.min(axis=0), np.abs(g).max(axis=0),
                                                           strict=True)}}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, PAIRS_SHA, load_graph

    if args.output.exists():
        raise FileExistsError(args.output)
    gpu = None
    if not args.preflight:
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('expected one NVIDIA GeForce RTX 3060')
        gpu = torch.cuda.get_device_name()
    pairs, _, _, _, ame12, _, kc, _, mbons = resolve(args)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    if any(anatomy.kind[body] != kind for body, kind in VPN.items()):
        raise ValueError('exact cross-matched VPN types differ')
    initial_retina = {body for body in anatomy.kind if anatomy.kind[body] in OPSINS and
                      anatomy.kind[body] != 'R1-R6' and anatomy.side[body] in ('L', 'R')}
    retina = [(body, anatomy.side[body], anatomy.kind[body]) for body in sorted(initial_retina)]
    retina += [(body, where[0], 'R1-R6') for body, where in sorted(anatomy.receptors.items())]
    counts = Counter(kind for _, _, kind in retina)
    if len({body for body, _, _ in retina}) != len(retina) or set(counts) != set(OPSINS):
        raise ValueError('unexpected retinal input families or duplicate retinal body')
    drive_ids = compact_indices(ctx['ids'], (body for body, _, _ in retina))
    positive_ids = compact_indices(ctx['ids'], VPN)
    sampled_retina = [body for kind in OPSINS for side in ('L', 'R')
                      for body in [x for x, s, k in retina if k == kind and s == side][:4]]
    relay_edges = []
    for target in VPN:
        for family in RELAY_TYPES:
            candidates = [(contacts, -source, edge) for source, edge, contacts in anatomy.inputs(target)
                          if anatomy.kind[source] == family]
            if candidates:
                contacts, minus_source, edge = max(candidates)
                relay_edges.append([-minus_source, target, edge, contacts, family])
    relays = sorted({row[0] for row in relay_edges})
    cohorts = {'mapped_vpn': list(VPN), 'aMe12': ame12, 'KCgamma_d': kc, 'MBON11': mbons,
               'motors': list(MOTOR_BODIES), 'sampled_retina': sampled_retina, 'parallel_relays': relays}
    bodies = [body for group in cohorts.values() for body in group]
    if len(set(bodies)) != len(bodies):
        raise ValueError('observed cohorts overlap')
    positions = {body: i for i, body in enumerate(bodies)}
    observe = compact_indices(ctx['ids'], bodies)
    edge_matrix = np.zeros((len(kc), len(VPN)), dtype=np.int32)
    edges = []
    for i, target in enumerate(kc):
        incoming = {source: (edge, n) for source, edge, n in anatomy.inputs(target) if source in VPN}
        for j, source in enumerate(VPN):
            if source in incoming:
                edge, contacts = incoming[source]
                edge_matrix[i, j] = contacts
                edges.append([source, target, edge, contacts])
    if len(edges) != 126 or np.isin([row[2] for row in edges], ctx['pairs']['edge_ids']).any():
        raise ValueError('direct VPN edges must be the pinned ordinary subset')
    anatomy.inputs.cache_clear()
    flash = UniformFlash(retina, args.sensitivity)
    blank = flash.frame(0, None)
    outer = FlightVision(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    outer = AdaptedFlightVision(outer, blank, baseline_scope='uniform band contrast from dark at the eye plane')
    levels = {band: flash.drive(flash.frame(ON, band), band) for band in MONO_LIGHT}
    if flash.drive(blank, None).any() or np.intersect1d(drive_ids, positive_ids).size:
        raise ValueError('dark or optical input reached the selective VPN drive')
    if not relays or any(values.max() <= 0 or values.min() < 0 or not np.isfinite(values).all()
                         for values in levels.values()):
        raise ValueError('missing observed relays or invalid retinal input')
    spec = GradedProjection(GATE, tuple(pairs), 0.)
    blank_indices = np.array([], dtype=np.intp)
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=outer, candidate_projections=(spec,),
                                    cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)) as circuit:
        if (circuit.reference.dt, circuit.reference.delay) != (.1, 18):
            raise RuntimeError('unexpected point clock')
        if args.preflight:
            probe = np.zeros((2, len(ctx['ids'])))
            probe[0, positive_ids] = SOURCE_KICK_MV
            control = circuit.advance(0, probe, observe_nodes=positive_ids)
            if control['spikes'][0].any() or not control['spikes'][1].all():
                raise RuntimeError('CPU selective pulse failed in the actual entry point')
            print(f'CPU preflight: {len(retina)} receptors, {len(edges)} VPN→KC pairs', flush=True)
            return
        collect(circuit, observe[:1], ON, [(ON, blank_indices, 0.)])
        parent = circuit.checkpoint()
        traces = {'dark': collect(circuit, observe, STOP, [(STOP, blank_indices, 0.)])}
        circuit.restore(parent)
        traces['selective_vpn'] = collect(circuit, observe, DIRECT_END,
                                          [(ON + 1, positive_ids, SOURCE_KICK_MV),
                                           (DIRECT_END, blank_indices, 0.)])
        contract = direct_contract(traces['dark'], traces['selective_vpn'], [positions[body] for body in kc],
                                   kc, edge_matrix, 18)
        print(json.dumps({'direct_contract': contract}, allow_nan=False), flush=True)
        if contract['passed']:
            for band, values in levels.items():
                circuit.restore(parent)
                traces[str(band)] = collect(circuit, observe, STOP,
                                            [(OFF, drive_ids, values), (STOP, blank_indices, 0.)])
                print(f'finished optical branch {band} nm', flush=True)
    channels = {arm: {group: response(trace, traces['dark'], [positions[body] for body in observed], observed)
                      for group, observed in cohorts.items()}
                for arm, trace in traces.items() if arm in ('468', '520')}
    args.output.mkdir()
    samples = np.unique(np.r_[np.arange(ON, DIRECT_END), np.arange(ON, STOP, 10), STOP - 1])
    raw = args.output / 'traces.npz'
    np.savez_compressed(raw, ticks=samples, spike_ticks=np.arange(ON, STOP), bodies=bodies,
                        selective_vpn_ticks=np.arange(ON, DIRECT_END),
                        **{f'{arm}_{field}': array if field == 'spikes' or arm == 'selective_vpn' else array[samples - ON]
                           for arm, trace in traces.items() for field, array in trace.items()})
    result = {'schema': 'mukha.native-kc-parallel-vpn-optical-diagnostic.v1',
              'graph_sha256': GRAPH_ID, 'mask_sha256': PAIRS_SHA, 'program_sha256': digest(Path(__file__)),
              'traces_sha256': digest(raw), 'gpu': gpu, 'dt_ms': .1, 'induction': False,
              'optical_on_off_ticks': [ON, OFF], 'stop_tick': STOP, 'typed_retina': dict(counts),
              'flash_relative_photon_flux': MONO_LIGHT, 'relative_opsin_captures': flash.catches,
              'optical_input_max_by_band': {band: float(value.max()) for band, value in levels.items()},
              'selective_vpn_kick_mv': SOURCE_KICK_MV, 'cohorts': cohorts, 'direct_edges': edges,
              'parallel_relay_edges': relay_edges,
              'direct_contract': contract, 'optical_responses': channels, 'physiology_accepted': False}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not contract['passed']:
        raise RuntimeError('VPN selective control failed, optical branches were skipped')
    print(json.dumps({arm: {group: {key: value for key, value in metric.items() if key != 'per_body'}
                            for group, metric in groups.items()} for arm, groups in channels.items()},
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'anatomy', 'sensitivity', 'cuda-toolkit-bin', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    run(parser.parse_args())
