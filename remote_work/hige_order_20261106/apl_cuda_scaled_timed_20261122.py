"""Capacity-checked CUDA timed candidate; no full-graph or physiology claim."""
import ctypes as ct

import numpy as np
import torch

from apl_cuda_contact_route import RouterCuda
from apl_cuda_forest import ForestCuda
from apl_full_graph_timed_v3 import TimedFullGraphReferenceV3
from apl_full_graph_cutover import FullGraphCutover
from apl_cuda_graph_capacity_20261122 import validate_capacity


class Buffers(ct.Structure):
    _fields_ = ([(name, ct.c_int32) for name in ('n', 'forest_n', 'local_n', 'slots', 'delay', 'refractory')] +
                [(name, ct.c_double) for name in ('a', 'b', 'c', 'rest', 'threshold', 'reset', 'pa', 'span',
                                                   'graded_factor')] +
                [(name, ct.c_void_p) for name in ('point_v', 'point_g', 'ready', 'point_ring', 'ordinary',
                    'sensory', 'allowed', 'spikes', 'apl_v', 'apl_g', 'local_ring', 'arrived_point',
                    'arrived_local', 'graph', 'membrane', 'forest_input', 'forest_output', 'csr_row',
                    'csr_col', 'project_parent', 'project_child', 'csr_weight', 'project_fraction',
                    'project_rest')])


def _device(value):
    value = np.ascontiguousarray(value)
    return torch.as_tensor(value.copy(), device='cuda')


def _span(tensor):
    return tensor.data_ptr(), tensor.numel()*tensor.element_size()


def _component_call(obj, name, *args):
    error = ct.create_string_buffer(4096)
    result = getattr(obj._lib, name)(obj._handle, *args, error, len(error))
    if result:
        raise RuntimeError(name + ': ' + error.value.decode('utf8', errors='replace'))


def _validate_geometry(cutover, params):
    if not isinstance(cutover, FullGraphCutover) or type(params.get('delay_ticks')) is not int:
        raise ValueError('Expected a validated graph and integer delay')
    boundary, matrix = cutover.boundary, cutover.matrix
    n = boundary.node_count
    row, col, weights = np.asarray(matrix.indptr), np.asarray(matrix.indices), np.asarray(matrix.data)
    apl = tuple(sorted(boundary.forests))
    if (type(n) is not int or len(apl) != 2 or row.dtype.kind not in 'iu' or col.dtype.kind not in 'iu' or
            row.shape != (n+1,) or col.ndim != 1 or weights.shape != col.shape or
            matrix.shape != (n,n) or len(row) == 0 or int(row[0]) != 0 or
            int(row[-1]) != len(col) or np.any(row[1:] < row[:-1]) or
            (len(col) and int(col.min()) < 0) or not np.isfinite(weights).all()):
        raise ValueError('Invalid CSR before int32 narrowing')
    forest = sum(boundary.forests[k].n for k in apl)
    local = sum(len(boundary.group_rows[(k,'pre')]) for k in apl)
    slots = params['delay_ticks'] + 1
    max_col = int(col.max(initial=-1))
    validate_capacity(n=n, forest=forest, local=local, slots=slots, edges=len(col), max_col=max_col)
    return {'n':n, 'forest':forest, 'local':local, 'slots':slots, 'edges':len(col),
            'contacts':len(boundary.source_row)}


def _reserve_device(bytes_needed, label):
    free, total = torch.cuda.mem_get_info()
    if type(bytes_needed) is not int or bytes_needed < 0 or free < bytes_needed:
        raise MemoryError(f'{label}: requires {bytes_needed} bytes, device reports {free} free of {total}')
    return {'free':int(free), 'total':int(total), 'conservative_required':bytes_needed}


class ScaledTimedCuda:
    """One-stream, fixed-buffer candidate derived from the bounded owner.

    CPU and device states are exchanged only at explicit run/checkpoint boundaries.
    A failed device series poisons the owner and never publishes a successful tick.
    """
    def __init__(self, cutover, params, sensory_mask, *, route_library, forest_library, timed_library):
        geometry = _validate_geometry(cutover, params)
        n, f, l, slots, edges, contacts = (geometry[k] for k in ('n','forest','local','slots','edges','contacts'))
        # Includes conservative per-component allowances and a 512 MiB reserve;
        # it is not a measurement or a guarantee against allocator failure.
        static_budget = (4*(n+1) + 12*edges + 128*n + 256*f + 256*l + 128*contacts +
                         slots*n + 8*slots*l + 512*1024*1024)
        self.memory_preflight = _reserve_device(static_budget, 'owner initial allocation')
        self.geometry = geometry
        self._closed, self._poisoned = False, False
        self._router, self._forest = None, None
        self._reference = TimedFullGraphReferenceV3(cutover, sensory_mask=sensory_mask, **params)
        self._reference.begin_run()
        ref = self._reference
        self.tick, self.apl = 0, ref.apl
        self.n, self.slots = ref.boundary.node_count, ref.delay + 1
        boundary = cutover.boundary
        parents, axial, cap, leak, rest = [], [], [], [], []
        local_par, local_ch, local_fr, local_rest = [], [], [], []
        self.forest_sizes, self.local_sizes = {}, {}
        offset = 0
        for key in self.apl:
            forest, projection = boundary.forests[key], boundary.projected[(key, 'pre')]
            self.forest_sizes[key] = forest.n
            self.local_sizes[key] = len(boundary.group_rows[(key, 'pre')])
            parents.append(np.where(forest.parent < 0, -1, forest.parent + offset))
            axial.append(forest.axial)
            cap.append(ref.cap[key]); leak.append(ref.leak[key])
            rest.append(np.full(forest.n, ref.apl_rest[key], dtype=np.float64))
            local_par.append(projection.parent + offset)
            local_ch.append(projection.child + offset)
            local_fr.append(projection.fraction)
            local_rest.append(np.full(self.local_sizes[key], ref.apl_rest[key], dtype=np.float64))
            offset += forest.n
        self.f, self.l = offset, sum(self.local_sizes.values())
        if (self.n,self.f,self.l,self.slots) != (n,f,l,slots):
            raise ValueError('Prepared geometry changed')
        parent = np.ascontiguousarray(np.concatenate(parents), dtype=np.int32)
        axial = np.ascontiguousarray(np.concatenate(axial), dtype=np.float64)
        cap, leak, rest = (np.ascontiguousarray(np.concatenate(x), dtype=np.float64) for x in (cap, leak, rest))
        initial = ref.checkpoint()
        host = {
            'point_v': initial['point_voltage'], 'point_g': initial['point_synapse'], 'ready': initial['ready_at'],
            'point_ring': initial['point_ring'].astype(np.uint8), 'ordinary': ref.ordinary.astype(np.uint8),
            'sensory': ref.sensory.astype(np.uint8), 'allowed': np.zeros(self.n, np.uint8),
            'spikes': np.zeros(self.n, np.uint8),
            'apl_v': np.concatenate([initial['apl_voltage'][i] for i in self.apl]),
            'apl_g': np.concatenate([initial['apl_synapse'][i] for i in self.apl]),
            'local_ring': np.concatenate([initial['local_ring'][i] for i in self.apl], axis=1),
            'arrived_point': np.zeros(self.n), 'arrived_local': np.zeros(self.l),
            'graph': np.zeros(self.n), 'membrane': np.zeros(self.f),
            'forest_input': np.zeros(self.f), 'forest_output': np.zeros(self.f),
            'csr_row': ref.cutover.matrix.indptr.astype(np.int32),
            'csr_col': ref.cutover.matrix.indices.astype(np.int32),
            'csr_weight': ref.cutover.matrix.data.astype(np.float64),
            'project_parent': np.concatenate(local_par).astype(np.int32),
            'project_child': np.concatenate(local_ch).astype(np.int32),
            'project_fraction': np.concatenate(local_fr).astype(np.float64),
            'project_rest': np.concatenate(local_rest).astype(np.float64)}
        self._owner_device = torch.cuda.current_device()
        self._buffers = {name: _device(value) for name, value in host.items()}
        self._layout = {name: (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tensor.device)
                        for name, tensor in self._buffers.items()}
        spans = sorted((p, p + self._buffers[name].numel()*self._buffers[name].element_size(), name)
                       for name, (p, _, _, _) in self._layout.items())
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError('Overlapping owned device buffers')
        self._stream = torch.cuda.Stream()
        if self._stream.cuda_stream in (0, 1, 2):
            raise ValueError('An explicit stream is required')
        self._timed = ct.CDLL(str(timed_library))
        for name in ('apl_small_timed_prepare', 'apl_small_timed_finish'):
            fn = getattr(self._timed, name)
            fn.argtypes = [ct.POINTER(Buffers), ct.c_int64, ct.c_void_p, ct.c_void_p,
                           ct.POINTER(ct.c_char), ct.c_size_t]
            fn.restype = ct.c_int
        q = self._config = Buffers()
        for name, value in (('n', self.n), ('forest_n', self.f), ('local_n', self.l),
                            ('slots', self.slots), ('delay', ref.delay), ('refractory', ref.refractory)):
            setattr(q, name, value)
        for name in ('a', 'b', 'c', 'rest', 'threshold', 'reset', 'pa', 'span', 'graded_factor'):
            setattr(q, name, getattr(ref, name))
        for name in self._buffers:
            setattr(q, name, self._buffers[name].data_ptr())
        try:
            self._router = RouterCuda(boundary, cutover.edge_weights, library=route_library)
            self._forest = ForestCuda(parent, axial, cap, leak, rest, ref.dt, capacity=1, library=forest_library)
            for obj, prefix, count in ((self._router, 'apl_route', 4), (self._forest, 'apl_forest', 3)):
                bind = getattr(obj._lib, prefix + '_bind_device')
                bind.argtypes = [ct.c_void_p] + [part for _ in range(count) for part in (ct.c_void_p, ct.c_size_t)] + \
                                [ct.c_void_p, ct.POINTER(ct.c_char), ct.c_size_t]
                bind.restype = ct.c_int
                for suffix in ('enqueue_device', 'finish_device'):
                    fn = getattr(obj._lib, prefix + '_' + suffix)
                    fn.argtypes, fn.restype = [ct.c_void_p, ct.POINTER(ct.c_char), ct.c_size_t], ct.c_int
            torch.cuda.synchronize()  # one setup boundary before first explicit-stream use
            for obj, prefix, names in ((self._router, 'apl_route', ('arrived_point', 'arrived_local', 'graph', 'membrane')),
                                       (self._forest, 'apl_forest', ('apl_v', 'forest_input', 'forest_output'))):
                flat = [part for name in names for part in _span(self._buffers[name])]
                _component_call(obj, prefix + '_bind_device', *flat, self._stream.cuda_stream)
        except Exception:
            self._poisoned = True
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def _guard(self):
        if self._closed or self._poisoned:
            raise RuntimeError('CUDA timed owner is closed or poisoned')
        if torch.cuda.current_device() != self._owner_device or self._stream.cuda_stream in (0, 1, 2):
            raise RuntimeError('CUDA owner or explicit stream changed')
        if set(self._buffers) != set(self._layout):
            raise RuntimeError('Device buffers changed')
        for name, tensor in self._buffers.items():
            if (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tensor.device) != self._layout[name]:
                raise RuntimeError('Device buffer changed: '+name)

    def _launch(self, phase, tick, input_tensor):
        error = ct.create_string_buffer(4096)
        fn = getattr(self._timed, 'apl_small_timed_' + phase)
        if fn(ct.byref(self._config), tick, input_tensor.data_ptr(), self._stream.cuda_stream, error, len(error)):
            raise RuntimeError(phase + ': ' + error.value.decode('utf8', errors='replace'))

    def _ensure_advance_capacity(self, ticks, mode):
        if (type(ticks) is not int or ticks < 1 or mode not in ('on','off') or
                self.tick > (1 << 63)-1-self.slots-self._reference.refractory-ticks):
            raise ValueError('Tick count exceeds safe integer range')
        per_tick = (41*self.n + 16*self.l + 32*self.f if mode == 'on' else
                    (33+self.slots)*self.n)
        # Includes both uploaded schedules, every captured trace, and headroom.
        need = ticks*(per_tick + 8*(self.n+self.f)) + 256*1024*1024
        return _reserve_device(need, 'bounded trace allocation')

    def advance(self, point_inputs, forest_inputs):
        self._guard()
        points = np.ascontiguousarray(point_inputs, dtype=np.float64)
        forests = np.ascontiguousarray(forest_inputs, dtype=np.float64)
        if (points.ndim != 2 or not 1 <= len(points) <= 10000 or points.shape[1] != self.n or
                forests.shape != (len(points), self.f) or not np.isfinite(points).all() or
                not np.isfinite(forests).all() or np.any(points[:, list(self.apl)] != 0)):
            raise ValueError('Invalid input schedule')
        self._ensure_advance_capacity(len(points), 'on')
        self._reference.begin_run()
        pd, fd = _device(points), _device(forests)
        trace_names = ('arrived_point', 'arrived_local', 'spikes', 'emitted_local', 'graph', 'membrane',
                       'forest_input', 'point_voltage', 'point_synapse', 'ready_at', 'apl_voltage', 'apl_synapse')
        sizes = (self.n, self.l, self.n, self.l, self.n, self.f, self.f, self.n, self.n, self.n, self.f, self.f)
        dtypes = (torch.float64, torch.float64, torch.uint8, torch.float64, torch.float64, torch.float64,
                  torch.float64, torch.float64, torch.float64, torch.int64, torch.float64, torch.float64)
        trace = {name: torch.empty((len(points), size), dtype=dtype, device='cuda')
                 for name, size, dtype in zip(trace_names, sizes, dtypes)}
        torch.cuda.synchronize()  # schedules and trace buffers become visible at run boundary
        q = self._buffers
        try:
            with torch.cuda.stream(self._stream):
                for k in range(len(points)):
                    tick = self.tick + k
                    self._launch('prepare', tick, fd[k])
                    _component_call(self._router, 'apl_route_enqueue_device')
                    _component_call(self._forest, 'apl_forest_enqueue_device')
                    self._launch('finish', tick, pd[k])
                    values = (q['arrived_point'], q['arrived_local'], q['spikes'], q['local_ring'][tick % self.slots],
                              q['graph'], q['membrane'], q['forest_input'], q['point_v'], q['point_g'], q['ready'],
                              q['apl_v'], q['apl_g'])
                    for name, value in zip(trace_names, values):
                        trace[name][k].copy_(value)
            _component_call(self._forest, 'apl_forest_finish_device')
            _component_call(self._router, 'apl_route_finish_device')
            self._stream.synchronize()
            result = {name: value.cpu().numpy().copy() for name, value in trace.items()}
            if any(value.dtype.kind == 'f' and not np.isfinite(value).all() for value in result.values()):
                raise RuntimeError('Nonfinite timed output')
            self.tick += len(points)
            return result
        except Exception:
            self._poisoned = True
            raise

    def checkpoint(self):
        self._guard()
        self._reference.begin_run()
        q = self._buffers
        data = {name: tensor.cpu().numpy().copy() for name, tensor in q.items()
                if name in ('point_v', 'point_g', 'ready', 'point_ring', 'apl_v', 'apl_g', 'local_ring')}
        state = {'version': 1, 'config_digest': self._reference.config_digest, 'tick': self.tick,
                 'point_voltage': data['point_v'], 'point_synapse': data['point_g'], 'ready_at': data['ready'],
                 'point_ring': data['point_ring'].astype(bool), 'apl_voltage': {}, 'apl_synapse': {}, 'local_ring': {}}
        foff, loff = 0, 0
        for key in self.apl:
            nf, nl = self.forest_sizes[key], self.local_sizes[key]
            state['apl_voltage'][key] = data['apl_v'][foff:foff+nf].copy()
            state['apl_synapse'][key] = data['apl_g'][foff:foff+nf].copy()
            state['local_ring'][key] = data['local_ring'][:, loff:loff+nl].copy()
            foff, loff = foff+nf, loff+nl
        self._reference.restore(state)  # validate before publishing
        return state

    def restore(self, state):
        self._guard()
        self._reference.restore(state)  # validate every field before mutating device state
        clean = self._reference.checkpoint()
        host = {'point_v': clean['point_voltage'], 'point_g': clean['point_synapse'], 'ready': clean['ready_at'],
                'point_ring': clean['point_ring'].astype(np.uint8),
                'apl_v': np.concatenate([clean['apl_voltage'][i] for i in self.apl]),
                'apl_g': np.concatenate([clean['apl_synapse'][i] for i in self.apl]),
                'local_ring': np.concatenate([clean['local_ring'][i] for i in self.apl], axis=1)}
        try:
            for name, value in host.items():
                self._buffers[name].copy_(_device(value))
            torch.cuda.synchronize()
            self.tick = clean['tick']
        except Exception:
            self._poisoned = True
            raise

    def close(self):
        if self._closed:
            return
        try:
            if self._forest is not None:
                self._forest.close()
            if self._router is not None:
                self._router.close()
        finally:
            self._closed = True
