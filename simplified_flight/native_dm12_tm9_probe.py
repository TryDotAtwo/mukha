"""Probe the Dm12→Tm9 replacement on the resident MaleCNS with a fixed blind background."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_gur_luminance_check import GratingDisplay, SOURCE_SHA256
from .native_tm_grating_check import left_paths
from .resident_lamina_ort_check import PARAMETERS
from .resident_ort_pilot import AdaptedFlightVision, GradedProjection, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES, compact_indices
from .t5_vs_opponency import GLUCL_REVERSAL_MV, GRAPH_ID
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy


CONTACT_SHA = '43962ccfb32562af8e80453e5db64e314436164ab8c3b8f348266a6619fac331'
INPUT_SHA = '5f949644d59c1d5a5bfe65c4a640ab6a2ca6fc01d1afd6d49cf14d0c1c2db7c7'
DT_MS = .1
GATE = 'Dm12_to_Tm9'
PULSE_DV = .02  # mV/tick, diagnostic subthreshold input, not a csChrimson conversion.
PERIOD, WIDTH, REPEATS = 250, 50, 25
PREFIX, TAIL = 32, 2000
TRAIN_END = PREFIX + PERIOD * REPEATS
END = TRAIN_END + TAIL
CHUNK = 32
EPS_MV = 2e-9


def resolve(args):
    for file, expected in ((args.contacts, CONTACT_SHA), (args.gur_input, INPUT_SHA), (args.source, SOURCE_SHA256)):
        if digest(file) != expected:
            raise ValueError(f'unexpected assay parent: {file}')
    contacts = json.loads(args.contacts.read_bytes())
    original = json.loads(args.gur_input.read_bytes())
    if contacts['input_sha256'] != INPUT_SHA or contacts['graph_sha256'] != GRAPH_ID:
        raise ValueError('Tm9 routes belong to another assay graph or cohort')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    registered = contacts['dm12_edges']['Tm9']['source_target_edge_contacts']
    pairs = []
    for source, target, edge, count in registered:
        if anatomy.kind[source] != 'Dm12' or anatomy.kind[target] != 'Tm9':
            raise ValueError('unexpected Dm12 route type')
        anatomy.verify_pair((source, target, count, edge))
        pairs.append((source, target, count))
    retinal_l3, relay, _, _ = left_paths(anatomy, args.l2_edges)
    sources = sorted({pre for pre, _, _ in pairs})
    targets = sorted({post for _, post, _ in pairs})
    cohort = {body for group in original['columns'].values() for body in group['Tm9']}
    if (len(registered), sum(row[2] for row in pairs), len(sources), len(targets), len(cohort - set(targets))) != (
            319, 815, 54, 164, 5) or not set(targets) <= cohort:
        raise ValueError('unexpected Dm12→Tm9 graph coverage')
    anatomy.inputs.cache_clear()
    return pairs, retinal_l3, relay, sources, targets, sorted(cohort - set(targets))


def pulse_at(ticks):
    offset = ticks - PREFIX
    return (offset >= 0) & (offset < PERIOD * REPEATS) & (offset % PERIOD < WIDTH)


def advance(circuit, stops, indices, observe, *, drive=True):
    buffer = np.zeros((CHUNK, len(circuit.body_ids)), dtype=np.float64)
    pieces = []
    for end in stops:
        while circuit.tick < end:
            start = circuit.tick
            step = min(end - start, CHUNK)
            if drive:
                buffer[:step, indices] = PULSE_DV * pulse_at(np.arange(start, start + step))[:, None]
            pieces.append(circuit.advance(start, buffer[:step], induction=0, observe_nodes=observe))
    return {field: np.concatenate([segment[field] for segment in pieces]) for field in pieces[0]}


def replay(volts, pairs, relay, sources, targets, ref):
    """Independent masked, silent-background recurrence for the two graded terms."""
    v0 = ref.rest
    dt = ref.dt
    rate = PARAMETERS['max_rate_per_contact_ms']
    slope = PARAMETERS['rise_mv']
    source_index = {body: i for i, body in enumerate(sources)}
    target_index = {body: i for i, body in enumerate(targets)}
    contacts = np.zeros((len(sources), len(targets)))
    for pre, post, count in pairs:
        contacts[source_index[pre], target_index[post]] = count * rate
    relay_counts = Counter()
    for _, post, count in relay:
        relay_counts[post] += count
    exc = -np.expm1(-dt * .5 * rate * np.asarray([relay_counts[body] for body in targets]))
    g0 = .5 * contacts.sum(axis=0)
    inh0 = -np.expm1(-dt * g0)
    # Differences from the rest equilibrium allow the IIR filters to start at zero.
    release = .5 * np.tanh((volts - v0) / (2 * slope))
    a = np.exp(-dt / PARAMETERS['release_tau_ms'])
    release = lfilter([1 - a], [1., -a], release, axis=0) @ contacts
    delay = ref.delay
    if delay:
        release = np.pad(release[:-delay], ((delay, 0), (0, 0)))
    b = np.exp(-dt / PARAMETERS['receptor_tau_ms'])
    g = g0 + lfilter([1 - b], [1., -b], release, axis=0)
    inh = -np.expm1(-dt * g)
    result = np.empty_like(inh)
    dv = np.zeros(len(targets))
    for i, k in enumerate(inh):
        dv = ref.a * (1 - exc - k) * dv + (GLUCL_REVERSAL_MV - v0) * (k - inh0)
        result[i] = dv
    return result


def compare(traces, layout, pairs, relay, ref, cut):
    sources, targets, controls = layout
    src = slice(0, len(sources))
    dst = slice(src.stop, src.stop + len(targets))
    other = slice(dst.stop, None)
    base, active, blocked = (traces[name]['point_voltage'] for name in ('gray', 'active', 'held'))
    delta = active[:, dst] - blocked[:, dst]
    expected = replay(active[:, src], pairs, relay, sources, targets, ref)
    onset = np.flatnonzero(np.max(np.abs(delta), axis=1) > EPS_MV)
    repeat_ok = all(np.array_equal(values[cut:], traces['restored'][name])
                    for name, values in traces['active'].items())
    silent = all(not traces[arm]['spikes'].any() for arm in ('gray', 'active', 'held'))
    silent_synapse = not any(traces[arm]['point_synapse'].any() for arm in ('gray', 'active', 'held'))
    error = float(np.max(np.abs(expected - delta)))
    control_error = float(max(np.abs(active[:, other] - base[:, other]).max(),
                              np.abs(blocked[:, dst] - base[:, dst]).max()))
    negative_targets = int((delta.min(axis=0) < -EPS_MV).sum())
    same_sources = bool(np.array_equal(active[:, src], blocked[:, src]))
    source_peak = float(np.max(active[:, src] - base[:, src]))
    passed = bool(silent and silent_synapse and same_sources and repeat_ok and source_peak > .5
                  and len(onset) and onset[0] == PREFIX + ref.delay and negative_targets == len(targets)
                  and np.max(delta) <= EPS_MV and control_error <= EPS_MV and error <= EPS_MV)
    return {'delivery_pass': passed, 'first_tm9_effect_tick': int(onset[0]) if len(onset) else None,
            'expected_tm9_arrival_tick': PREFIX + ref.delay, 'drive_peak_mv': source_peak,
            'peak_tm9_hyperpolarization_mv': float(-delta.min()), 'negative_tm9_targets': negative_targets,
            'noncontact_tm9_controls': len(controls), 'control_maximum_error_mv': control_error,
            'independent_replay_error_mv': error, 'same_dm12_source_trace': same_sources,
            'observed_spikes_zero': silent, 'observed_ordinary_synapse_zero': silent_synapse,
            'restored_tail_exact': repeat_ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'source', 'gur-input', 'contacts', 'cuda-toolkit-bin', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--first-pulse-only', action='store_true', help='Run the same controls for 16 ms after onset.')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    gpu = None
    if not args.preflight:
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('expected one NVIDIA GeForce RTX 3060')
        gpu = torch.cuda.get_device_name()
    pairs, retinal_l3, relay, sources, targets, controls = resolve(args)
    display = GratingDisplay(json.loads(args.source.read_bytes())['stimulus'], background='author-blank')
    vision = FlightVision(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    blank = EyeFrame(0, display.right, display.right)
    projector = AdaptedFlightVision(vision, blank, baseline_scope='fixed blind-assay background')
    if projector.project(blank)[1].any():
        raise RuntimeError('blind assay retinal input must be zero')
    from male_cns_artificial_profile_20261122 import load_graph
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx['ids']
    bodies = sources + targets + controls + list(MOTOR_BODIES)
    observe = compact_indices(ids, bodies)
    drive = observe[:len(sources)]
    spec = GradedProjection(GATE, tuple(pairs), GLUCL_REVERSAL_MV)
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, tm2_projections=relay, additional_ort_projections=retinal_l3,
                                    candidate_projections=(spec,),
                                    cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)) as circuit:
        del ctx
        ref = circuit.reference
        if ref.dt != DT_MS or not 2 < ref.delay <= CHUNK:
            raise RuntimeError('unexpected point clock or route delay')
        cut = PREFIX + ref.delay // 2
        if args.preflight:
            short = advance(circuit, (PREFIX + 2,), drive, observe)
            if short['point_voltage'][-1, :len(sources)].min() <= ref.rest or short['spikes'].any():
                raise RuntimeError('short CPU input check did not yield selective subthreshold drive')
            print('CPU preflight: verified cohort, graph, ownership and nonzero subthreshold input', flush=True)
            return
        end = PREFIX + 160 if args.first_pulse_only else END
        start = circuit.checkpoint()
        traces = {'gray': advance(circuit, (end,), drive, observe, drive=False)}
        circuit.restore(start)
        first = advance(circuit, (cut,), drive, observe)
        mid = circuit.checkpoint()
        pending = mid.candidates[0].route.history
        if np.ptp(pending, axis=0).min() <= 0:
            raise RuntimeError('chosen restart has an empty Dm12 release history')
        last = advance(circuit, (end,), drive, observe)
        traces['active'] = {field: np.concatenate((values, last[field])) for field, values in first.items()}
        circuit.restore(mid)
        traces['restored'] = advance(circuit, (end,), drive, observe)
        circuit.restore(start)
        circuit.hold_candidate_release_at_rest(GATE, True)
        traces['held'] = advance(circuit, (end,), drive, observe)
        result = compare(traces, (sources, targets, controls), pairs, relay, ref, cut)
    args.output.mkdir()
    samples = np.unique(np.r_[np.arange(PREFIX + 2 * CHUNK), np.arange(0, end, 10), end - 1])
    filename = args.output / 'voltages.npz'
    np.savez_compressed(filename, ticks=samples, bodies=bodies,
                        **{name: traces[name]['point_voltage'][samples] for name in ('gray', 'active', 'held')})
    result.update(schema='mukha.native-dm12-tm9-engineering-sign.v1', graph_sha256=GRAPH_ID, gpu=gpu,
                  program_sha256=digest(Path(__file__)), contacts_sha256=CONTACT_SHA, traces_sha256=digest(filename),
                  induction=False, physiology_accepted=False, dt_ms=DT_MS, reversal_mv=GLUCL_REVERSAL_MV,
                  drive_mv_per_tick=PULSE_DV, pulse_count=1 if args.first_pulse_only else REPEATS,
                  pulse_width_ticks=WIDTH, pulse_period_ticks=PERIOD, pulse_start_tick=PREFIX,
                  total_ticks_per_arm=end, restart_tick=cut, sources=sources, targets=targets,
                  scope='fixed blind background; diagnostic point drive mirrors timing only; no calcium or gain fit')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result['delivery_pass']:
        raise RuntimeError('Dm12→Tm9 delivery differed from the declared engineering contract')


if __name__ == '__main__':
    main()
