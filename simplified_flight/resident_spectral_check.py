"""Exercise candidate chromatic routes from physical eyes on the complete CPU graph."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_vision import _EyeSampler, _pinned_bytes
from .lamina_ort import LaminaOrt, OrtCheckpoint
from .optics import SPECTRAL_BANDS_NM, SpectralSpot
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .r8_panel_vision import NEAREST_FORWARD_LENSES, R8_BODIES, REGISTRATION_SHA256
from .resident_pilot import MOTOR_BODIES, ResidentPilot, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_r8_panel_check import GRADED_PARAMETERS, METU_BODIES, MI15_BODIES, first_difference


R7 = (199908, 208565)
DM9 = (25973, 27886)
MONITOR = (*R7, *R8_BODIES, *DM9, *MI15_BODIES, *METU_BODIES)
# Rh4 and Rh6 independently normalized to their own reference bands (Sharkey Data 1).
RESPONSES = ((1., .0859343), (.6244575, 1.))
# Point drive chosen before testing to keep the isolated input subthreshold.
INPUT_MV_PER_TICK = .02
SPECTRAL_SHAPE = (96, 192, 2)
INHIBITORY_REVERSAL_MV = -70.
SPOT_XZ_MM = (1.1075122717448451, 1.9590752058182548)
SPOT_RADIUS_MM = .14

# Each tuple is (incoming CSR index, source body, destination body, contacts).
PAIRS = {
    'r7_r8': ((18951954, 199908, 231360, 10), (18717437, 208565, 192346, 12)),
    'r8_r7': ((18786288, 231360, 199908, 18), (18850802, 192346, 208565, 32)),
    'retina_dm9': ((6226533, 199908, 25973, 16), (6226539, 231360, 25973, 31),
                   (6629944, 208565, 27886, 22), (6629940, 192346, 27886, 42)),
    'dm9_retina': ((18786284, 25973, 199908, 47), (18951951, 25973, 231360, 49),
                   (18850798, 27886, 208565, 75), (18717432, 27886, 192346, 74)),
    'r8_mi15': ((16933450, 231360, 126639, 17), (16686627, 192346, 122042, 32)),
    'mi15_metu': ((12886358, 126639, 71867, 18), (12372748, 122042, 67136, 27)),
    'r7_metu': ((12886424, 199908, 71867, 5), (12372810, 208565, 67136, 1)),
}
INHIBITORY = frozenset(('r7_r8', 'r8_r7', 'retina_dm9', 'r7_metu'))


class SpectralPanelVision:
    """Project registered narrowband eye pixels onto the four specified receptors."""

    def __init__(self, body_ids, registration_path):
        registration = json.loads(_pinned_bytes(registration_path, REGISTRATION_SHA256))
        columns = {row['r8y']: row['candidate_rays'] for row in registration['results']}
        angles = []
        for body, lens in zip(R8_BODIES, NEAREST_FORWARD_LENSES):
            ray = next(row for row in columns[body] if row['right_lens_author_row'] == lens)
            angles.append((ray['azimuth_deg'], ray['elevation_deg']))
        self._sampler = _EyeSampler(np.asarray(angles), SPECTRAL_SHAPE)
        compact = np.asarray(compact_indices(body_ids, (*R7, *R8_BODIES)), dtype=np.intp)
        self._order = np.argsort(compact)
        self.indices = compact[self._order]
        self.indices.setflags(write=False)

    def photon_flux(self, eyes):
        bands = eyes.right_spectral
        if (not isinstance(bands, np.ndarray) or bands.shape != SPECTRAL_SHAPE or
                bands.dtype != np.float32 or not np.isfinite(bands).all() or
                bands.min() < 0 or bands.max() > 1):
            raise ValueError('the spectral check requires both physical right-eye photon bands')
        sampler = self._sampler
        return (bands[sampler.rows, sampler.columns] * sampler.weights[:, :, None]).sum(axis=1)

    def project(self, eyes):
        # Rows are columns of the eye, output sorted for the ordinary resident pilot.
        excitation = (np.asarray(RESPONSES) @ self.photon_flux(eyes).T).reshape(-1)
        return self.indices, INPUT_MV_PER_TICK * excitation[self._order]


@dataclass(frozen=True, slots=True)
class SpectralSnapshot:
    point: dict
    graded: tuple[OrtCheckpoint, ...]
    cuts: frozenset[str]


class SpectralCircuit(CpuCircuit):
    """One owner per replacement pair, simultaneous sampled graded input."""

    def __init__(self, ctx, boundary_dir):
        weights = ctx['weight']
        edges = np.asarray([row[0] for group in PAIRS.values() for row in group], dtype=np.intp)
        if len(edges) != len(np.unique(edges)) or np.isin(edges, ctx['pairs']['edge_ids']).any():
            raise ValueError('the retinal replacement overlaps another edge owner')
        columns = {}
        for name, group in PAIRS.items():
            selected, src, dst, counts = np.asarray(group, dtype=np.intp).T
            pre = ctx['col'][selected]
            post = np.searchsorted(ctx['row'][1:], selected, side='right')
            if (not np.array_equal(ctx['ids'][pre], src) or not np.array_equal(ctx['ids'][post], dst) or
                    not np.array_equal(ctx['counts'][selected], counts) or
                    not np.array_equal(weights[selected], .02 * counts)):
                raise ValueError(f'the exact graph rows for {name} differ')
            columns[name] = (pre, post, counts)
        ordinary_weights = weights[edges].copy()
        weights[edges] = 0.
        try:
            super().__init__(ctx, boundary_dir, point_callback=self._grade)
        finally:
            weights[edges] = ordinary_weights
        ref = self.reference
        if np.any(ref.cutover.matrix.data[edges]) or np.isin(edges, ref.boundary.edge_id).any():
            raise RuntimeError('the ordinary graph retained a replaced pair')
        self.routes = {}
        for name, col in columns.items():
            parameters = GRADED_PARAMETERS | {'chloride_mv': INHIBITORY_REVERSAL_MV if name in INHIBITORY else 0.}
            operator = LaminaOrt(*col, dt_ms=ref.dt, delay_ticks=ref.delay, baseline_pre_mv=ref.rest,
                                 release_midpoint_mv=ref.rest, **parameters)
            tonic = operator.baseline_delta_mv(np.full(len(operator.target_indices), ref.rest))
            self.routes[name] = operator, tonic
        self.cuts = frozenset()

    def _grade(self, tick, voltage, allowed):
        deltas = []
        for name, (operator, tonic) in self.routes.items():
            dst = operator.target_indices
            value = operator.advance(tick, voltage[operator.source_indices], voltage[dst])
            if name in self.cuts:
                # Freeze stimulus modulation while retaining the tonic shunt at this voltage.
                value = operator.baseline_delta_mv(voltage[dst])
            active = allowed[dst]
            deltas.append((dst[active], (value - tonic)[active]))
        for dst, value in deltas:
            voltage[dst] += value

    def checkpoint(self):
        states = tuple(route.checkpoint() for route, _ in self.routes.values())
        if any(state.tick != self.tick for state in states):
            raise RuntimeError('the point and graded clocks disagree')
        return SpectralSnapshot(super().checkpoint(), states, self.cuts)

    def restore(self, state):
        if (not isinstance(state, SpectralSnapshot) or len(state.graded) != len(self.routes) or
                not state.cuts <= self.routes.keys() or
                any(route.tick != state.point['point']['tick'] for route in state.graded)):
            raise ValueError('incompatible retinal checkpoint')
        super().restore(state.point)
        for (route, _), saved in zip(self.routes.values(), state.graded):
            route.restore(saved)
        self.cuts = state.cuts


def check_cut_phase():
    """A depolarized target must keep the same tonic shunt before arrival."""
    def replay(cuts):
        connection = LaminaOrt([0], [1], [10], dt_ms=.1, delay_ticks=2, baseline_pre_mv=-52.,
                               release_midpoint_mv=-52.,
                               **(GRADED_PARAMETERS | {'chloride_mv': INHIBITORY_REVERSAL_MV}))
        owner = SimpleNamespace(routes={'inhibition': (connection, connection.baseline_delta_mv([-52.]))},
                                cuts=cuts)
        for tick in range(3):
            points = np.array([-51., -51.])
            SpectralCircuit._grade(owner, tick, points, np.ones(2, dtype=bool))
            yield points[1]

    intact, fixed = list(replay(set())), list(replay({'inhibition'}))
    if intact[:2] != fixed[:2] or not intact[2] < fixed[2] < -51.:
        raise AssertionError(f'cut changed tonic shunt or arrival: {intact}, {fixed}')


def direct_suppression_bound(reference, photon_flux):
    """Can even saturated reciprocal release oppose the direct input at rest?"""
    out = {}
    reversal_gap = reference.rest - INHIBITORY_REVERSAL_MV
    for name, receptor, spectral_fraction, pair_rows in (
            ('r7_green', 0, RESPONSES[0][1], PAIRS['r8_r7']),
            ('r8_uv', 1, RESPONSES[1][0], PAIRS['r7_r8'])):
        drive = INPUT_MV_PER_TICK * spectral_fraction * photon_flux[receptor]
        present = pair_rows[0][-1] * GRADED_PARAMETERS['max_rate_per_contact_ms']
        needed = 2. / reference.dt * math.log1p(drive / reversal_gap)
        out[name] = {'direct_drive_mv_per_tick': drive, 'present_max_rate_per_ms': present,
                     'required_rate_if_presynaptic_saturated_per_ms': needed,
                     'direct_only_cannot_drop_below_rest': present <= needed}
    return out


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    check_cut_phase()
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx['ids']
    vision = SpectralPanelVision(ids, args.registration)
    circuit = SpectralCircuit(ctx, args.boundary_dir)
    del ctx

    def make_flight(wavelength, lit):
        cockpit = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                          neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY)
        pilot = ResidentPilot(circuit, ids, vision, monitor_bodies=MONITOR)
        pulse = (0, 200) if lit else (200, 400)
        spot = SpectralSpot(SPOT_XZ_MM, SPOT_RADIUS_MM, wavelength, 1., pulse)
        return EmbodiedFlight(PitchBench(0.), cockpit, pilot, (5., 3.), side_attitude_panel=True,
                              spectral_spot=spot)

    parent = circuit.checkpoint()
    arms = (
        ('dark', 375, False, ()), ('uv', 375, True, ()), ('green', 517, True, ()),
        ('uv_hiscl1_cut', 375, True, ('r7_r8',)), ('green_hiscl1_cut', 517, True, ('r8_r7',)),
        ('green_ort_cut', 517, True, ('retina_dm9',)), ('uv_metu_cut', 375, True, ('r7_metu',)),
    )
    flux, frames, traces, commands = {}, {}, {}, {}
    for name, wavelength, lit, cuts in arms:
        print(f'Running {name}', flush=True)
        circuit.restore(parent)
        circuit.cuts = frozenset(cuts)
        flight = make_flight(wavelength, lit)
        craft, body = flight.advance(induction=False)
        if circuit.tick != body.tick or craft.applied[1] != 0.:
            raise AssertionError('the first applied physical input or clocks differ')
        commands[name] = body.controls.pitch
        flux[name] = vision.photon_flux(flight.eyes)
        frames[name] = flight.eyes
        traces[name] = flight.pilot.last_trace

    np.savez_compressed(args.output / 'spectral_cns_traces.npz', **{
        f'{arm}_{field}': value for arm, data in traces.items() for field, value in data.items()})
    for cut, source in (('uv_hiscl1_cut', 'uv'), ('green_hiscl1_cut', 'green'),
                        ('green_ort_cut', 'green'), ('uv_metu_cut', 'uv')):
        for key in ('left_rgb', 'right_rgb', 'left_spectral', 'right_spectral'):
            if getattr(frames[cut], key).tobytes() != getattr(frames[source], key).tobytes():
                raise AssertionError(f'cut {cut} changed the physical exposure')
    for side in ('left', 'right'):
        uv, green = [getattr(frames[name], f'{side}_spectral') for name in ('uv', 'green')]
        if (not uv[..., 0].any() or not np.array_equal(uv[..., 0], green[..., 1]) or
                uv[..., 1].any() or green[..., 0].any() or
                not np.array_equal(getattr(frames['uv'], f'{side}_rgb'), getattr(frames['green'], f'{side}_rgb'))):
            raise AssertionError('the two colors differ in dose, geometry or RGB context')
    if (np.any(flux['dark']) or not .99 <= flux['uv'][0, 0] <= 1. or
            flux['uv'][0, 0] != flux['green'][0, 1] or flux['uv'][1].any() or flux['green'][1].any()):
        raise AssertionError('the test did not illuminate the specified column alone')

    voltage = {name: data['point_voltage'][:, len(MOTOR_BODIES):] for name, data in traces.items()}
    delay = circuit.reference.delay
    causal = {}
    for cut, source, target, expected in (
            ('uv_hiscl1_cut', 'uv', 231360, delay), ('green_hiscl1_cut', 'green', 199908, delay),
            ('green_ort_cut', 'green', 25973, delay), ('uv_metu_cut', 'uv', 71867, delay)):
        change = voltage[cut] - voltage[source]
        selected = MONITOR.index(target)
        by_body = first_difference(change)
        first = by_body[selected]
        if min(tick for tick in by_body if tick is not None) != expected or first != expected or change[first, selected] <= 0.:
            raise AssertionError(f'incorrect inhibitory cut phase or sign in {cut}: {by_body}')
        causal[cut] = {'target': target, 'first_tick': first, 'cut_minus_intact_mv': float(change[-1, selected]),
                       'first_by_body': dict(zip(MONITOR, by_body))}
    ort_return = causal['green_ort_cut']['first_by_body'][199908]
    ort_delta = voltage['green_ort_cut'][:, MONITOR.index(199908)] - voltage['green'][:, MONITOR.index(199908)]
    earliest_return = 2 * delay + 1
    if ort_return is None or ort_return < earliest_return or np.any(ort_delta[:earliest_return]) or ort_delta[-1] <= 0.:
        raise AssertionError(f'incorrect Dm9 return phase or sign at {ort_return}')

    result = {'scope': 'acute physical eye input through pinned full MaleCNS CPU with candidate graded relations',
              'graph_sha256': GRAPH_ID, 'induction': False, 'apl': True, 'tick_ms': circuit.reference.dt,
              'cut_control': 'freeze stimulus modulation, retain tonic conductance',
              'observation_body_ids': (*MOTOR_BODIES, *MONITOR), 'ticks_per_arm': len(voltage['dark']),
              'wavelength_nm': SPECTRAL_BANDS_NM, 'relative_response_weights': RESPONSES,
              'point_input_mv_per_tick': INPUT_MV_PER_TICK, 'replaced_pairs': PAIRS,
              'engineering_profile': dict(GRADED_PARAMETERS, inhibitory_reversal_mv=INHIBITORY_REVERSAL_MV),
              'arm_conditions': {name: {'wavelength_nm': nm, 'lit': lit, 'cuts': cuts}
                                 for name, nm, lit, cuts in arms},
              'detected_relative_photons': {k: v.tolist() for k, v in flux.items()},
              'direct_conductance_limits': direct_suppression_bound(circuit.reference, (flux['green'][0, 1], flux['uv'][0, 0])),
              'causal_cuts': causal, 'earliest_possible_dm9_return_tick': earliest_return,
              'dark_mv': voltage['dark'][-1].tolist(),
              'delta_from_dark_mv': {k: (v[-1] - voltage['dark'][-1]).tolist() for k, v in voltage.items()},
              'any_observed_spikes': {k: bool(v['spikes'].any()) for k, v in traces.items()},
              'terminal_physical_pitch': commands,
              'trace_sha256': sha256((args.output / 'spectral_cns_traces.npz').read_bytes()).hexdigest()}
    (args.output / 'spectral_cns_result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                                         encoding='utf-8')
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('graph-dir', 'pairs', 'boundary-dir', 'library-dir', 'body', 'asset-manifest', 'registration', 'output'):
        parser.add_argument(f'--{option}', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
