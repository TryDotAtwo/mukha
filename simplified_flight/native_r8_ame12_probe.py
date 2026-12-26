"""Route a diagnostic 470 nm eye exposure to typed R8 and observe the flight mask."""

import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision, _pinned_bytes
from .l3_spectral_capture import SENSITIVITY_SHA
from .resident_ort_pilot import AdaptedFlightVision, GradedProjection, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES, compact_indices
from .t5_ct1_slice import GRAPH_ID
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy


ANATOMY_SHA = '3d626dfe412acd0e43fdfc3351b0af8ef2d1a3290731d28d89365fa572302ba0'
WAVELENGTH_NM = 470
DT_MS = .1
ON, OFF, STOP = 200, 2200, 3200
CHUNK = 32
MAX_DV_MV = .02
GATE = 'r8_ach_ame12'
EPS_MV = 2e-9
OPSINS = {'R8p': 'rh5', 'R8y': 'rh6'}


def resolve(args):
    source = json.loads(_pinned_bytes(args.anatomy, ANATOMY_SHA))
    if source['graph_sha256'] != GRAPH_ID or digest(args.pairs) != source['selected_pairs_sha256']:
        raise ValueError('wrong pinned MaleCNS or flight mask')
    _pinned_bytes(args.graph_dir / 'nodes.feather', source['nodes_sha256'])
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    pairs = []
    for row in source['photoreceptors_to_aMe12']:
        for pre, post, edge, count in row['edges']:
            if anatomy.kind[pre] in OPSINS:
                anatomy.verify_pair((pre, post, count, edge))
                pairs.append((pre, post, count))
    if (len(pairs), sum(row[2] for row in pairs)) != (287, 1682):
        raise ValueError('unexpected R8p/R8y pair coverage')
    active_sources = sorted(body for body, kind in anatomy.kind.items()
                            if kind in OPSINS and anatomy.side[body] in ('L', 'R'))
    sides = [anatomy.side[body] for body in active_sources]
    types = [anatomy.kind[body] for body in active_sources]
    pairs = [row for row in pairs if anatomy.side[row[0]] in ('L', 'R')]
    right_targets = {post for pre, post, _ in pairs if anatomy.side[pre] == 'R'}
    with np.load(args.pairs, allow_pickle=False) as mask:
        pre, post = (anatomy.ids[mask[field]].tolist() for field in ('pre', 'post'))
    mbons = sorted(source['aMe12_to_masked_gamma_d_by_mbon'], key=int)
    kc = sorted({body for body, target in zip(pre, post, strict=True)
                 if str(target) in mbons and anatomy.kind[body] == 'KCg-d'})
    reached = sorted({edge[0] for row in source['aMe12_to_masked_gamma_d_by_mbon'].values()
                      for edge in row['gamma_d_to_mbon_mask_edges']})
    targets = sorted({post for _, post, _ in pairs})
    if (sides.count('R'), sides.count('L'), len(targets), len(kc), len(reached)) != (409, 402, 6, 201, 83):
        raise ValueError('unexpected eyes, aMe12 or KCγd cohort')
    anatomy.inputs.cache_clear()
    return pairs, active_sources, sides, types, targets, right_targets, kc, reached, list(map(int, mbons))


class UniformR8Exposure:
    """Uniform monochromatic input at the eye plane for a separate lab assay."""

    def __init__(self, source_indices, sides, types, sensitivity):
        self.indices = np.asarray(source_indices)
        self.left = np.asarray(sides) == 'L'
        data = np.genfromtxt(BytesIO(_pinned_bytes(sensitivity, SENSITIVITY_SHA)), delimiter=',', names=True)
        self.catches = {}
        for receptor, opsin in OPSINS.items():
            column = np.maximum(data[opsin], 0.)
            self.catches[receptor] = float(np.interp(WAVELENGTH_NM, data['wls'], column / column.max()))
        self.sensitivity = np.asarray([self.catches[receptor] for receptor in types])
        self.rgb = np.full((96, 192, 3), .2, dtype=np.float32)
        self.rgb.setflags(write=False)

    def frame(self, tick, light):
        shape = (*self.rgb.shape[:2], 1)
        left = np.zeros(shape, dtype=np.float32)
        right = np.full(shape, float(light), dtype=np.float32)
        left.setflags(write=False)
        right.setflags(write=False)
        return EyeFrame(tick, self.rgb, self.rgb, left, right)

    def project(self, eyes):
        flux = np.empty(len(self.indices))
        for field, mask in ((eyes.left_spectral, self.left), (eyes.right_spectral, ~self.left)):
            if field.shape != (*self.rgb.shape[:2], 1) or field.dtype != np.float32:
                raise ValueError('wrong eye photon band')
            level = float(field[0, 0, 0])
            if not 0 <= level <= 1 or not np.all(field == level):
                raise ValueError('uniform optical diagnostic expects one bounded level per eye')
            flux[mask] = level
        return self.indices, MAX_DV_MV * self.sensitivity * flux


def advance(circuit, eyes, observe, stop, *, lit):
    trace = []
    drive = np.zeros((CHUNK, len(circuit.body_ids)), dtype=np.float64)
    for end in sorted({boundary for boundary in (ON, OFF, stop) if circuit.tick < boundary <= stop}):
        indices, levels = eyes.project(eyes.frame(circuit.tick, lit and ON <= circuit.tick < OFF))
        drive[:, indices] = levels
        while circuit.tick < end:
            step = min(CHUNK, end - circuit.tick)
            trace.append(circuit.advance(circuit.tick, drive[:step], induction=0, observe_nodes=observe))
    return {name: np.concatenate([chunk[name] for chunk in trace]) for name in trace[0]}


def compare(traces, sources, targets, right_targets, downstream, reached, mbons, delay):
    a0, a1 = len(sources), len(sources) + len(targets)
    k1 = a1 + len(downstream)
    k_reached = np.asarray([a1 + downstream.index(body) for body in reached])
    gray, led, held = (traces[name]['point_voltage'] for name in ('gray', 'led', 'held'))
    via_r8 = led - held
    induced = led - gray
    first = np.flatnonzero(np.max(np.abs(via_r8[:, a0:a1]), axis=1) > EPS_MV)
    first_tick = int(first[0]) if first.size else None
    early = via_r8[ON + delay:ON + 2 * delay, a0:a1].max(axis=0)
    excitatory = {body for body, peak in zip(targets, early, strict=True) if peak > EPS_MV}
    same_input_at_arrival = np.array_equal(led[:ON + delay + 1, :a0], held[:ON + delay + 1, :a0])
    preflight_order = first_tick == ON + delay and same_input_at_arrival and excitatory == right_targets

    def group(indices):
        return {'led_minus_gray_max_abs_mv': float(np.abs(induced[:, indices]).max()),
                'led_minus_held_max_abs_mv': float(np.abs(via_r8[:, indices]).max()),
                'spikes_by_arm': {arm: int(trace['spikes'][:, indices].sum()) for arm, trace in traces.items()}}

    witnesses = {body: group(a0 + targets.index(body)) for body in sorted(right_targets)}
    witnesses.update({body: group(a1 + downstream.index(body)) for body in (44069, 520206)})
    witnesses.update({body: group(k1 + index) for index, body in enumerate(mbons)})
    return {'delivery_pass': preflight_order, 'expected_first_arrival_tick': ON + delay,
            'first_attributable_ame12_tick': first_tick, 'same_r8_input_through_first_arrival': same_input_at_arrival,
            'ame12_with_early_positive_attributable_response': sorted(excitatory),
            'r8': group(slice(a0)), 'ame12': group(slice(a0, a1)),
            'all_selected_gamma_d': group(slice(a1, k1)), 'directly_accessible_gamma_d': group(k_reached),
            'mbon11': group(slice(k1, k1 + len(mbons))), 'motors': group(slice(k1 + len(mbons), None)),
            'named_witnesses': witnesses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'anatomy', 'sensitivity', 'cuda-toolkit-bin', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    gpu = None
    if not args.preflight:
        if args.output.exists():
            raise FileExistsError(args.output)
        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('expected one NVIDIA GeForce RTX 3060')
        gpu = torch.cuda.get_device_name()
    pairs, sources, sides, types, targets, right_targets, kc, reached, mbons = resolve(args)
    from male_cns_artificial_profile_20261122 import load_graph
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx['ids']
    bodies = sources + targets + kc + mbons + list(MOTOR_BODIES)
    observe = compact_indices(ids, bodies)
    eye = UniformR8Exposure(observe[:len(sources)], sides, types, args.sensitivity)
    blank = eye.frame(0, False)
    outer = FlightVision(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    outer = AdaptedFlightVision(outer, blank, baseline_scope='R8 optical isolation at common background')
    outer_idx, outer_input = outer.project(eye.frame(ON, True))
    if outer_input.any() or np.intersect1d(outer_idx, eye.indices).size:
        raise RuntimeError('optical isolation changed the modeled R1–R6 point input')
    spec = GradedProjection(GATE, tuple(pairs), 0.)
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=outer, candidate_projections=(spec,),
                                    cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin)) as circuit:
        del ctx
        ref = circuit.reference
        if ref.dt != DT_MS or ref.delay != 18:
            raise RuntimeError('unexpected point clock or delay')
        if args.preflight:
            # Place the 20 ms LED edge immediately after two genuine no-light ticks for preflight.
            off_idx, off = eye.project(eye.frame(ON - 1, False))
            on_idx, on = eye.project(eye.frame(ON, True))
            buffer = np.zeros((4, len(ids)), dtype=np.float64)
            buffer[:2, off_idx] = off
            buffer[2:, on_idx] = on
            short = circuit.advance(0, buffer, induction=0, observe_nodes=observe)
            delta = short['point_voltage'][2, :len(sources)] - short['point_voltage'][1, :len(sources)]
            if not np.all(delta[~eye.left] > 0) or delta[eye.left].any():
                raise RuntimeError('preflight did not resolve subthreshold R8 optical input')
            if np.any(short['point_voltage'][2, len(sources):] != short['point_voltage'][1, len(sources):]):
                raise RuntimeError('short optical pulse reached downstream before its delay')
            print(f'CPU preflight: {len(sources)} typed R8, {len(pairs)} exact pairs; optical input distinguished', flush=True)
            return
        parent = circuit.checkpoint()
        traces = {'gray': advance(circuit, eye, observe, STOP, lit=False)}
        circuit.restore(parent)
        traces['led'] = advance(circuit, eye, observe, STOP, lit=True)
        circuit.restore(parent)
        circuit.hold_candidate_release_at_rest(GATE, True)
        traces['held'] = advance(circuit, eye, observe, STOP, lit=True)
        result = compare(traces, sources, targets, right_targets, kc, reached, mbons, ref.delay)
    args.output.mkdir()
    samples = np.unique(np.r_[np.arange(ON - 4, ON + 40), np.arange(0, STOP, 10), STOP - 1])
    raw = args.output / 'traces.npz'
    np.savez_compressed(raw, ticks=samples, spike_ticks=np.arange(STOP), bodies=bodies, **{
        f'{arm}_{name}': value[samples] if name != 'spikes' else value
        for arm, data in traces.items() for name, value in data.items()})
    result.update(schema='mukha.native-r8-ame12-optical-diagnostic.v1', gpu=gpu, induction=False,
                  graph_sha256=GRAPH_ID, mask_sha256=digest(args.pairs), program_sha256=digest(Path(__file__)),
                  traces_sha256=digest(raw), dt_ms=DT_MS, on_off_ticks=[ON, OFF], stop_tick=STOP,
                  wavelength_nm=WAVELENGTH_NM, illuminated_eye='R', relative_capture=eye.catches,
                  max_input_mv_per_tick=MAX_DV_MV, expected_directly_reached_ame12=sorted(right_targets),
                  owned_pairs=len(pairs), owned_contacts=sum(row[2] for row in pairs), r8_bodies=sources,
                  ame12_bodies=targets, gamma_d_bodies=kc, mbon11_bodies=mbons, physiology_accepted=False)
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({name: result[name] for name in ('delivery_pass', 'first_attributable_ame12_tick', 'ame12',
                                                     'all_selected_gamma_d', 'mbon11')}), flush=True)
    return 0 if result['delivery_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
