"""Locate direction-sensitive signals across the whole resident point population."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import binocular_neck_yaw_native as yaw
from . import binocular_population_contrast as population
from .binocular_native_on import parents, specifications
from .binocular_native_replay import FLOOR_MV
from .binocular_pitch_excursion_capture import HOLD
from .native_t5_check import same_bytes
from .resident_ort_pilot import ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_visual_population import Anatomy
from .vs_native_off_population import digest


class Exposure:
    """Collect the completed tick on the owning stream. Keep only one exposure."""
    def __init__(self, owner, n):
        self.count = 0
        with torch.cuda.stream(owner.stream):
            self.v = torch.empty((HOLD, n), device=owner.stream.device, dtype=torch.float64)
            self.s = torch.empty_like(self.v, dtype=torch.uint8)
        original = owner.step_device

        def step(tick, *args, **kwargs):
            if tick != self.start + self.count or self.count >= HOLD:
                raise RuntimeError('observer clock mismatch')
            original(tick, *args, **kwargs)
            self.v[self.count].copy_(owner.workspace['point_v'])
            self.s[self.count].copy_(owner.workspace['spikes'])
            self.count += 1

        owner.step_device = step

    def advance(self, pilot, frame):
        self.start, self.count = frame.tick, 0
        pilot.advance_held(frame.tick, frame, 25., HOLD, induction=False)
        if self.count != HOLD:
            raise RuntimeError('incomplete observation')


def run(args, *, fork_probe=None):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    start = perf_counter()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('expose one device per diagnostic')
    result_dir = args.evidence / args.branch
    original = json.loads((result_dir / 'result.json').read_bytes())
    if (original['graph_sha256'] != GRAPH_ID or original['induction'] is not False
            or not original['active_checkpoint_repeat']
            or digest(result_dir / 'traces.npz') != original['traces_sha256']):
        raise ValueError('expected a completed checkpoint experiment')
    pitch = args.branch == 'population'
    args.capture = args.parents / 'capture.json' if pitch else args.evidence / 'optics/result.json'
    args.frames = args.capture.with_name('frames.npz')
    args.projector_reference = args.parents / 'result.json'
    if digest(args.capture) != original['capture_sha256'] or digest(args.frames) != original['frames_sha256']:
        raise ValueError('stimulus differs')
    args.graph_dir = Path('inputs/graph')
    args.receptor_table = Path('inputs/receptor_path_status.csv')
    reader = population.pitch.read_capture if pitch else yaw.read_capture
    _, _, projector, frames, ticks, onset, *_ = reader(args, GRAPH_ID)
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    specs = population.population_routes if pitch else specifications
    routes, joint, _, _ = specs(anatomy, parents(args.parents, GRAPH_ID))
    off_file = args.parents / 'off_paths.json'
    if digest(off_file) != original['off_paths_sha256']:
        raise ValueError('OFF inputs differ')
    off = json.loads(off_file.read_bytes())
    ctx = load_graph(args.graph_dir, Path('inputs/pairs.npz'), Path('inputs/libraries'), True)
    ids = ctx['ids']
    n = len(ids)
    if n != 167216 or len(ctx['col']) != 25587572 or not np.array_equal(ids, anatomy.ids):
        raise ValueError('graph layout differs')
    kinds = [anatomy.kind[int(i)] or 'untyped' for i in ids]
    anatomy.inputs.cache_clear()
    del anatomy
    directions = ('positive', 'negative')
    bodies = original['observed_bodies']
    selected = ('point_voltage', 'point_synapse', 'spikes')
    with np.load(result_dir / 'traces.npz', allow_pickle=False) as trace:
        ref = {(name, field): trace[name + '_' + field] for name in directions for field in selected}
        if not np.array_equal(trace['bodies'], bodies):
            raise ValueError('monitor identity mismatch')

    with ExitStack() as scope:
        def build():
            runtime = ResidentOrtCircuit(ctx, Path('inputs/boundary'), l1_edges=Path('inputs/l1_direct_edges.csv'),
                l2_edges=Path('inputs/l2_direct_edges.csv'), projector=projector, cuda_toolkit_bin=Path('/usr/local/cuda/bin'),
                additional_ort_projections=off['retina_to_l3'], tm2_projections=off['lamina_to_tm'],
                t5_projections=off['tm_to_t5'], candidate_projections=routes, joint_t4=joint)
            scope.callback(runtime.close)
            return runtime.make_pilot(monitor_bodies=bodies[len(MOTOR_BODIES):])
        pilots = [build()] if fork_probe is not None else [build(), build()]
        del ctx
        for frame in frames['zero'][:onset]:
            pilots[0].advance_held(frame.tick, frame, 25., HOLD, induction=False)
        fork = pilots[0].checkpoint()
        if fork_probe is not None:
            return fork_probe(pilots[0], fork, ids, bodies, frames['positive'][onset], ref, original)
        for pilot in pilots:
            pilot.restore(fork)
        taps = [Exposure(p.circuit._cuda, n) for p in pilots]
        a, b = taps
        peak = torch.zeros(n, dtype=torch.float64, device='cuda')
        counts = torch.zeros((3, n), dtype=torch.int64, device='cuda')
        first_v = torch.full((n,), len(ticks)*HOLD, dtype=torch.int64, device='cuda')
        first_s = first_v.clone()
        torch.cuda.synchronize()
        print('two owners, fork', fork.tick, 'exposures', len(ticks)-onset, flush=True)
        for j in range(onset, len(ticks)):
            for name, observer, pilot in zip(directions, taps, pilots, strict=True):
                observer.advance(pilot, frames[name][j])
                offset = int(ticks[j])-fork.tick
                for field in selected:
                    if not same_bytes(ref[name, field][offset:offset + HOLD], pilot.last_trace[field]):
                        raise RuntimeError(f'parent mismatch at {ticks[j]} {name} {field}')
            # The ordinary pilot call already synchronizes its observed outputs.
            # Finish the reader before either stream can recycle the buffers.
            dv = (a.v - b.v).abs_()
            peak = torch.maximum(peak, dv.amax(dim=0))
            ds = a.s != b.s
            counts[0] += a.s.sum(dim=0)
            counts[1] += b.s.sum(dim=0)
            counts[2] += ds.sum(dim=0)
            for first, mask in ((first_v, dv > FLOOR_MV), (first_s, ds)):
                index = mask.to(torch.uint8).argmax(dim=0)
                first.copy_(torch.where(mask.any(dim=0), torch.minimum(first, index + int(ticks[j])), first))
            torch.cuda.current_stream().synchronize()
        peaks, counts, first_v, first_s = [x.cpu().numpy() for x in (peak, counts, first_v, first_s)]
        if not np.isfinite(peaks).all() or not np.any(peaks > FLOOR_MV):
            raise RuntimeError('missing or nonfinite positive control')
        end = len(ticks) * HOLD
        first_v[first_v == end] = -1
        first_s[first_s == end] = -1
    changed = np.flatnonzero(peaks > FLOOR_MV)
    spiking = np.flatnonzero(counts[2])
    def by_type(indices):
        return dict(Counter(kinds[i] for i in indices).most_common())
    folder = args.evidence / (args.branch + '_boundary')
    folder.mkdir(exist_ok=False)
    path = folder / 'cells.npz'
    np.savez_compressed(path, body=ids, peak_abs_mv=peaks, positive_spikes=counts[0], negative_spikes=counts[1],
                        differing_ticks=counts[2], first_voltage_tick=first_v, first_spike_tick=first_s)
    out = dict(branch=args.branch, graph_sha256=GRAPH_ID, gpu=torch.cuda.get_device_name(),
               parent_traces_sha256=original['traces_sha256'], parent_observations_bitwise=True,
               ticks=[fork.tick, end], n=n, voltage_floor_mv=FLOOR_MV, above_floor=len(changed),
               voltage_by_type=by_type(changed), spike_change_by_type=by_type(spiking),
               different_spike_cells=len(spiking), spike_counts=counts.sum(axis=1).tolist(),
               first_voltage_tick=int(first_v[changed].min()),
               first_spike_tick=int(first_s[spiking].min()) if len(spiking) else None,
               cells_sha256=digest(path), wall_seconds=perf_counter()-start,
               scope='Positive versus negative, all point slots after reset. Separate APL cable states are outside this observation.')
    (folder / 'result.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('branch', choices=['yaw', 'population'])
    parser.add_argument('--parents', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    run(parser.parse_args())
