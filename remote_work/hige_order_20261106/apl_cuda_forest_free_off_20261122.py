"""Versioned fixed-mode entry with a forest-free diagnostic point owner.

The caller must independently establish the provenance of graph_source_sha256.
This unchecked off owner makes no physiological or checked-on claim.
"""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch


INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1
RESERVE = 256 * 1024 * 1024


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
    return torch.as_tensor(np.ascontiguousarray(value).copy(), device='cuda')


def _file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _config_sha(graph_source_sha256, library_sha256, params, arrays):
    h = hashlib.sha256(b'forest-free-off-point-owner-v1\0')
    h.update(json.dumps({'graph_source_sha256': graph_source_sha256, 'timed_library_sha256': library_sha256,
                         'params': params}, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
    for name, value in arrays:
        value = np.ascontiguousarray(value)
        h.update(json.dumps([name, value.dtype.str, value.shape], separators=(',', ':')).encode())
        h.update(memoryview(value).cast('B'))
    return h.hexdigest()


def _validate(row, col, weight, sensory, params, graph_source_sha256):
    if type(graph_source_sha256) is not str or re.fullmatch('[0-9a-f]{64}', graph_source_sha256) is None:
        raise ValueError('Expected a pinned graph SHA-256')
    keys = {'dt', 'rest', 'reset', 'threshold', 'membrane', 'synapse', 'refractory', 'delay'}
    if type(params) is not dict or set(params) != keys:
        raise ValueError('Invalid point parameters')
    if (type(params['delay']) is not int or not 1 <= params['delay'] < INT32_MAX or
            type(params['refractory']) is not int or not 1 <= params['refractory'] <= INT32_MAX):
        raise ValueError('Invalid delay or refractory interval')
    clean = dict(params)
    for name in keys - {'delay', 'refractory'}:
        if type(params[name]) not in (int, float) or not math.isfinite(params[name]):
            raise ValueError('Invalid parameter ' + name)
        clean[name] = float(params[name])
    if min(clean['dt'], clean['membrane'], clean['synapse']) <= 0:
        raise ValueError('Invalid positive time constant')
    row, col, weight, sensory = (np.asarray(x) for x in (row, col, weight, sensory))
    if (sensory.ndim != 1 or sensory.dtype.kind not in 'biu' or not 1 <= len(sensory) <= 200000 or
            np.any((sensory != 0) & (sensory != 1))):
        raise ValueError('Invalid sensory mask')
    n, slots = len(sensory), clean['delay'] + 1
    if (row.ndim != 1 or row.dtype.kind not in 'iu' or row.shape != (n + 1,) or
            col.ndim != 1 or col.dtype.kind not in 'iu' or weight.ndim != 1 or weight.dtype.kind not in 'fiu' or
            len(col) != len(weight) or len(col) > INT32_MAX or int(row[0]) != 0 or
            int(row[-1]) != len(col) or np.any(row[1:] < row[:-1]) or
            (len(row) and int(row.max()) > INT32_MAX) or (len(row) and int(row.min()) < 0) or
            (len(col) and (int(col.min()) < 0 or int(col.max()) >= n)) or slots * n > INT32_MAX):
        raise ValueError('Invalid point CSR or queue capacity')
    if not np.isfinite(weight).all():
        raise ValueError('Nonfinite graph weights')
    row = np.ascontiguousarray(row, dtype=np.int32)
    col = np.ascontiguousarray(col, dtype=np.int32)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    sensory = np.ascontiguousarray(sensory, dtype=np.uint8)
    if not np.isfinite(weight).all():
        raise ValueError('Weight conversion overflow')
    return row, col, weight, sensory, clean


def _reserve(required, label):
    free, total = torch.cuda.mem_get_info()
    if type(required) is not int or required < 0 or int(free) < required:
        raise MemoryError(label + ': insufficient free VRAM after reserve')
    return {'free_bytes': int(free), 'total_bytes': int(total), 'required_bytes': required,
            'reserve_bytes': RESERVE}


class ForestFreeOffOwner:
    """Original point graph on a fixed explicit stream; no passive forest."""

    def __init__(self, row, col, weight, sensory, params, *, graph_source_sha256, timed_library):
        row, col, weight, sensory, p = _validate(row, col, weight, sensory, params, graph_source_sha256)
        self.n, self.delay, self.refractory = len(sensory), p['delay'], p['refractory']
        self.slots = self.delay + 1
        self._mode, self._closed, self._poisoned, self.tick = 'off', False, False, 0
        self.graph_source_sha256 = graph_source_sha256
        self.timed_library_sha256 = _file_sha(timed_library)
        self.config_digest = _config_sha(graph_source_sha256, self.timed_library_sha256, p,
                                          [('row', row), ('col', col), ('weight', weight), ('sensory', sensory)])
        static_bytes = (4 * (self.n + 1) + 12 * len(col) + (64 + self.slots) * self.n +
                        8 * self.slots + RESERVE)
        self.memory_preflight = _reserve(static_bytes, 'static owner allocation')
        dt, tm, ts = p['dt'], p['membrane'], p['synapse']
        a, b = math.exp(-dt / tm), math.exp(-dt / ts)
        delta = (dt / tm) * ((tm - ts) / ts)
        c = (a * (dt / tm) * (1. if delta == 0 else -math.expm1(-delta) / delta)
             if abs(delta) < 1e-4 else (a - b) * ts / (tm - ts))
        host = {'point_v': np.full(self.n, p['rest'], np.float64), 'point_g': np.zeros(self.n),
                'ready': np.zeros(self.n, np.int64), 'point_ring': np.zeros((self.slots, self.n), np.uint8),
                'ordinary': np.ones(self.n, np.uint8), 'sensory': sensory, 'allowed': np.zeros(self.n, np.uint8),
                'spikes': np.zeros(self.n, np.uint8), 'apl_v': np.zeros(1), 'apl_g': np.zeros(1),
                'local_ring': np.zeros((self.slots, 1)), 'arrived_point': np.zeros(self.n),
                'arrived_local': np.zeros(1), 'graph': np.zeros(self.n), 'membrane': np.zeros(1),
                'forest_input': np.zeros(1), 'forest_output': np.zeros(1), 'csr_row': row, 'csr_col': col,
                'csr_weight': weight, 'project_parent': np.zeros(1, np.int32),
                'project_child': np.zeros(1, np.int32), 'project_fraction': np.zeros(1), 'project_rest': np.zeros(1)}
        self._owner_device = torch.cuda.current_device()
        self._buffers = {name: _device(value) for name, value in host.items()}
        self._layout = {name: (value.data_ptr(), tuple(value.shape), value.dtype, value.device)
                        for name, value in self._buffers.items()}
        spans = sorted((v.data_ptr(), v.data_ptr() + v.numel() * v.element_size())
                       for v in self._buffers.values() if v.numel())
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError('Overlapping device allocations')
        self._stream = torch.cuda.Stream()
        if self._stream.cuda_stream in (0, 1, 2):
            raise ValueError('Explicit CUDA stream required')
        self._timed = ct.CDLL(str(timed_library))
        for name in ('apl_small_timed_prepare', 'apl_small_timed_finish'):
            fn = getattr(self._timed, name)
            fn.argtypes = [ct.POINTER(Buffers), ct.c_int64, ct.c_void_p, ct.c_void_p,
                           ct.POINTER(ct.c_char), ct.c_size_t]
            fn.restype = ct.c_int
        q = self._config = Buffers()
        for name, value in (('n', self.n), ('forest_n', 1), ('local_n', 1), ('slots', self.slots),
                            ('delay', self.delay), ('refractory', self.refractory), ('a', a), ('b', b), ('c', c),
                            ('rest', p['rest']), ('reset', p['reset']), ('threshold', p['threshold']),
                            ('pa', 1.), ('span', 1.), ('graded_factor', -math.expm1(-dt / ts))):
            setattr(q, name, value)
        for name, value in self._buffers.items():
            setattr(q, name, value.data_ptr())
        torch.cuda.synchronize()
        self.last_window_preflight = None

    @property
    def mode(self):
        return self._mode

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    def _guard(self):
        if (self._closed or self._poisoned or self._mode != 'off' or
                torch.cuda.current_device() != self._owner_device or self._stream.cuda_stream in (0, 1, 2)):
            raise RuntimeError('Invalid forest-free owner or CUDA stream')
        if set(self._buffers) != set(self._layout):
            raise RuntimeError('Device buffer set changed')
        for name, value in self._buffers.items():
            if (value.data_ptr(), tuple(value.shape), value.dtype, value.device) != self._layout[name]:
                raise RuntimeError('Device buffer changed: ' + name)

    def _launch(self, phase, tick, value):
        error = ct.create_string_buffer(4096)
        fn = getattr(self._timed, 'apl_small_timed_' + phase)
        if fn(ct.byref(self._config), tick, value.data_ptr(), self._stream.cuda_stream, error, len(error)):
            raise RuntimeError(phase + ': ' + error.value.decode('utf8', errors='replace'))

    def advance(self, point_inputs):
        self._guard()
        inputs = np.asarray(point_inputs)
        if (inputs.dtype != np.float64 or inputs.ndim != 2 or not 1 <= len(inputs) <= 10000 or
                inputs.shape[1] != self.n or not np.isfinite(inputs).all() or
                self.tick > INT64_MAX - self.slots - self.refractory - len(inputs)):
            raise ValueError('Invalid point input window or tick range')
        required = len(inputs) * (41 + self.slots) * self.n + RESERVE + 8
        self.last_window_preflight = _reserve(required, 'point input and trace')
        drive, zero = _device(inputs), _device(np.zeros(1))
        trace = {name: torch.empty((len(inputs), self.n), dtype=dtype, device='cuda') for name, dtype in (
            ('arrived_point', torch.float64), ('spikes', torch.uint8), ('point_voltage', torch.float64),
            ('point_synapse', torch.float64), ('ready_at', torch.int64))}
        trace['point_ring'] = torch.empty((len(inputs), self.slots, self.n), dtype=torch.uint8, device='cuda')
        torch.cuda.synchronize()
        q = self._buffers
        try:
            with torch.cuda.stream(self._stream):
                for k in range(len(inputs)):
                    tick = self.tick + k
                    self._launch('prepare', tick, zero)
                    q['graph'].zero_()
                    self._launch('finish', tick, drive[k])
                    for name, value in (('arrived_point', q['arrived_point']), ('spikes', q['spikes']),
                                        ('point_voltage', q['point_v']), ('point_synapse', q['point_g']),
                                        ('ready_at', q['ready']), ('point_ring', q['point_ring'])):
                        trace[name][k].copy_(value)
            self._stream.synchronize()
            output = {name: value.cpu().numpy().copy() for name, value in trace.items()}
            if any(value.dtype.kind == 'f' and not np.isfinite(value).all() for value in output.values()):
                raise RuntimeError('Nonfinite point result')
            self.tick += len(inputs)
            return output
        except Exception:
            self._poisoned = True
            raise

    def checkpoint(self):
        self._guard()
        q = self._buffers
        return {'version': 1, 'mode': 'off', 'config_digest': self.config_digest, 'tick': self.tick,
                'point_voltage': q['point_v'].cpu().numpy().copy(),
                'point_synapse': q['point_g'].cpu().numpy().copy(),
                'ready_at': q['ready'].cpu().numpy().copy(), 'point_ring': q['point_ring'].cpu().numpy().copy()}

    def restore(self, state):
        self._guard()
        keys = {'version', 'mode', 'config_digest', 'tick', 'point_voltage', 'point_synapse', 'ready_at', 'point_ring'}
        if (type(state) is not dict or set(state) != keys or type(state['version']) is not int or
                state['version'] != 1 or state['mode'] != 'off' or state['config_digest'] != self.config_digest or
                type(state['tick']) is not int or not 0 <= state['tick'] <=
                INT64_MAX - self.slots - self.refractory - 10000):
            raise ValueError('Incompatible forest-free snapshot')
        def checked(name, dtype, shape):
            value = np.asarray(state[name])
            if (value.dtype != np.dtype(dtype) or value.shape != shape or
                    (value.dtype.kind == 'f' and not np.isfinite(value).all())):
                raise ValueError('Invalid snapshot field: ' + name)
            return value.copy()
        clean = {'point_v': checked('point_voltage', 'float64', (self.n,)),
                 'point_g': checked('point_synapse', 'float64', (self.n,)),
                 'ready': checked('ready_at', 'int64', (self.n,)),
                 'point_ring': checked('point_ring', 'uint8', (self.slots, self.n))}
        if np.any(clean['ready'] < 0) or np.any(clean['point_ring'] > 1):
            raise ValueError('Invalid point events or refractory state')
        try:
            for name, value in clean.items():
                self._buffers[name].copy_(_device(value))
            torch.cuda.synchronize()
            self.tick = state['tick']
        except Exception:
            self._poisoned = True
            raise

    def close(self):
        if not self._closed:
            self._stream.synchronize()
            self._closed = True


def create_fixed_mode_owner(mode, **kwargs):
    """Dispatch before constructing an owner; on remains guarded-only."""
    if mode == 'off':
        return ForestFreeOffOwner(**kwargs)
    if mode == 'on':
        from apl_cuda_guarded_owner_20261122 import GuardedOnOwner
        return GuardedOnOwner(**kwargs)
    raise ValueError('Expected fixed mode on or off')
