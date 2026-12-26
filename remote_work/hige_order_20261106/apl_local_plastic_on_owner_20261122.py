"""Unchecked small-graph diagnostic joining APL and binary-spike local edges.

This is not the checked full-graph owner or a biological execution verdict.
The caller must not mutate private buffers or enqueue work on the owner's stream.
"""
import copy
import ctypes as ct
import hashlib
import json

import numpy as np
import torch

from apl_full_graph_cutover import FullGraphCutover
from apl_cuda_scaled_timed_20261122 import ScaledTimedCuda, _component_call, _device
from apl_cuda_forest_free_off_20261122 import _file_sha, _reserve, RESERVE
from apl_local_plastic_off_owner_20261122 import (
    LocalPlasticOffOwner, BridgeBinding, GatherBinding, _selection,
)


def _on_digest(point_digest, graph_sha, libraries, values):
    h = hashlib.sha256(json.dumps({'schema': 'small-local-on-owner-v1', 'point': point_digest,
        'graph': graph_sha, 'libraries': libraries}, sort_keys=True, separators=(',', ':')).encode())
    for name, value in values:
        value = np.ascontiguousarray(value)
        h.update(json.dumps([name, value.dtype.str, value.shape], separators=(',', ':')).encode())
        h.update(memoryview(value).cast('B'))
    return h.hexdigest()


class LocalPlasticOnDiagnostic(LocalPlasticOffOwner):
    """A bounded experimental composition; no checked verdict is exposed."""
    def __init__(self, row, col, counts, weight, boundary, params, sensory, *, graph_source_sha256,
                 local_edge_ids, teacher, group_ids, groups, route_library, forest_library,
                 timed_library, bridge_library, gather_library):
        # Validate the complete contact mapping and all local inputs before GPU allocation.
        full = FullGraphCutover(row, col, counts, weight, boundary)
        pp = {'dt': params['dt_ms'], 'rest': params['rest_mv'], 'reset': params['reset_mv'],
              'threshold': params['threshold_mv'], 'membrane': params['tau_m_ms'],
              'synapse': params['tau_s_ms'], 'refractory': params['refractory_ticks'],
              'delay': params['delay_ticks']}
        values = _selection(row, col, weight, sensory, pp, graph_source_sha256,
                            local_edge_ids, teacher, group_ids, groups)
        (row, col, weight, sensory, p, ids, rows, local_weight, ordinary, pre, teacher,
         gids, groups, coefficients, h) = values
        apl = np.asarray(sorted(full.boundary.forests), dtype=np.int64)
        target = np.searchsorted(row[1:], ids, side='right')
        if (np.intersect1d(ids, full.boundary.edge_id).size or np.isin(pre, apl).any() or
                np.isin(target, apl).any() or np.isin(teacher, apl).any()):
            raise ValueError('Local edges and teachers must be ordinary point neurons')
        cutover = FullGraphCutover(row, col, counts, ordinary, full.boundary)
        self._bridge_handle, self._gather_handle = ct.c_void_p(), ct.c_void_p()
        self._closed = False
        self._point = ScaledTimedCuda(cutover, params, sensory, route_library=route_library,
                                      forest_library=forest_library, timed_library=timed_library)
        try:
            self.n, self.k, self.slots, self.delay = len(sensory), len(ids), p['delay']+1, p['delay']
            self._groups, self._dt = len(groups), h
            libraries = {name: _file_sha(path) for name, path in (
                ('route', route_library), ('forest', forest_library), ('timed', timed_library),
                ('bridge', bridge_library), ('gather', gather_library))}
            self.config_digest = _on_digest(self._point._reference.config_digest, graph_source_sha256,
                libraries, [('original_weight', weight), ('counts', counts), ('local_edge_ids', ids),
                            ('local_rows', rows), ('local_weight', local_weight), ('pre', pre),
                            ('teacher', teacher), ('group_ids', gids), ('groups', groups),
                            ('coefficients', coefficients)])
            self.edge_accounting = {'original_edges': len(weight), 'apl_edges': len(full.boundary.edge_id),
                'local_edges': len(ids), 'ordinary_edges': len(weight)-len(ids)-len(full.boundary.edge_id),
                'partition_complete': True}
            amount = (groups.nbytes + coefficients.nbytes + gids.nbytes + pre.nbytes + teacher.nbytes +
                      rows.nbytes + local_weight.nbytes + self.k*40 + self.slots*self.k*8 + 4 + RESERVE)
            _reserve(int(amount), 'small local APL-on configuration')
            state = np.zeros((self.k, 5)); state[:, 3] = 1.
            host = {'parameters': groups, 'coefficients': coefficients, 'group_ids': gids, 'pre': pre,
                    'teacher': teacher, 'state': state, 'ring': np.zeros((self.slots, self.k)),
                    'failure': np.zeros(1, np.int32), 'rows': rows, 'weights': local_weight}
            self._local = {name: _device(value) for name, value in host.items()}
            self._layout = {name: (x.data_ptr(), tuple(x.shape), x.dtype, x.device)
                            for name, x in self._local.items()}
            self._bridge, self._gather = ct.CDLL(str(bridge_library)), ct.CDLL(str(gather_library))
            for lib, prefix, binding in ((self._bridge, 'apl_local_bridge', BridgeBinding),
                                         (self._gather, 'apl_local_gather', GatherBinding)):
                create = getattr(lib, prefix+'_create')
                create.argtypes = [ct.POINTER(binding), ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_size_t]
                create.restype = ct.c_int
                destroy = getattr(lib, prefix+'_destroy'); destroy.argtypes = [ct.c_void_p]
            self._bridge.apl_local_bridge_enqueue.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int, ct.c_void_p, ct.c_size_t]
            self._bridge.apl_local_bridge_enqueue.restype = ct.c_int
            self._gather.apl_local_gather_enqueue.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_size_t]
            self._gather.apl_local_gather_enqueue.restype = ct.c_int
            torch.cuda.synchronize()
            self._bind(0)
            self._safe = self.checkpoint()
        except Exception:
            self.close()
            raise

    def advance(self, point_inputs, forest_inputs, induction):
        self._guard()
        points, forests = np.asarray(point_inputs), np.asarray(forest_inputs)
        if (type(induction) is not int or induction not in (0, 1) or points.dtype != np.float64 or
                forests.dtype != np.float64 or points.ndim != 2 or not 1 <= len(points) <= 4096 or
                points.shape[1] != self.n or forests.shape != (len(points), self._point.f) or
                not np.isfinite(points).all() or not np.isfinite(forests).all() or
                np.any(points[:, list(self._point.apl)] != 0)):
            raise ValueError('Invalid small local APL-on schedule')
        p, q = self._point, self._local
        p._ensure_advance_capacity(len(points), 'on')
        amount = int(len(points)*(self.n*self.slots + self.k*(40+8*self.slots) +
                                  8*p.l*self.slots) + RESERVE)
        _reserve(amount, 'small local APL-on trace')
        p._reference.begin_run()
        pd, fd = _device(points), _device(forests)
        names = ('arrived_point', 'arrived_local', 'spikes', 'emitted_local', 'graph', 'membrane',
                 'forest_input', 'point_voltage', 'point_synapse', 'ready_at', 'apl_voltage', 'apl_synapse')
        sizes = (self.n, p.l, self.n, p.l, self.n, p.f, p.f, self.n, self.n, self.n, p.f, p.f)
        types = (torch.float64, torch.float64, torch.uint8, torch.float64, torch.float64, torch.float64,
                 torch.float64, torch.float64, torch.float64, torch.int64, torch.float64, torch.float64)
        trace = {name: torch.empty((len(points), size), dtype=dtype, device='cuda')
                 for name, size, dtype in zip(names, sizes, types)}
        trace['point_ring'] = torch.empty((len(points), self.slots, self.n), dtype=torch.uint8, device='cuda')
        trace['apl_ring'] = torch.empty((len(points), self.slots, p.l), dtype=torch.float64, device='cuda')
        trace['local_state'] = torch.empty((len(points), self.k, 5), dtype=torch.float64, device='cuda')
        trace['release_ring'] = torch.empty((len(points), self.slots, self.k), dtype=torch.float64, device='cuda')
        torch.cuda.synchronize()  # setup boundary, before the first enqueue
        try:
            with torch.cuda.stream(p._stream):
                q['failure'].zero_()
                for offset in range(len(points)):
                    tick = p.tick + offset
                    p._launch('prepare', tick, fd[offset])
                    error = ct.create_string_buffer(1024)
                    if self._bridge.apl_local_bridge_enqueue(self._bridge_handle, tick, induction, error, len(error)):
                        raise RuntimeError('bridge: '+error.value.decode())
                    _component_call(p._router, 'apl_route_enqueue_device')
                    _component_call(p._forest, 'apl_forest_enqueue_device')
                    if self._gather.apl_local_gather_enqueue(self._gather_handle, tick, error, len(error)):
                        raise RuntimeError('gather: '+error.value.decode())
                    p._launch('finish', tick, pd[offset])
                    b = p._buffers
                    values = (b['arrived_point'], b['arrived_local'], b['spikes'], b['local_ring'][tick % self.slots],
                              b['graph'], b['membrane'], b['forest_input'], b['point_v'], b['point_g'], b['ready'],
                              b['apl_v'], b['apl_g'])
                    for name, value in zip(names, values): trace[name][offset].copy_(value)
                    for name, value in (('point_ring', b['point_ring']), ('apl_ring', b['local_ring']),
                                        ('local_state', q['state']), ('release_ring', q['ring'])):
                        trace[name][offset].copy_(value)
            _component_call(p._forest, 'apl_forest_finish_device')
            _component_call(p._router, 'apl_route_finish_device')
            p._stream.synchronize()
            if int(q['failure'].cpu().numpy()[0]) != 0: raise RuntimeError('local device failure')
            result = {name: value.cpu().numpy().copy() for name, value in trace.items()}
            if any(v.dtype.kind == 'f' and not np.isfinite(v).all() for v in result.values()):
                raise RuntimeError('nonfinite combined result')
            p.tick += len(points)
            self._safe = self.checkpoint()
            return result
        except Exception:
            p._poisoned = True
            raise

    def checkpoint(self):
        self._guard()
        return {'version': 1, 'mode': 'local_on_diagnostic', 'config_digest': self.config_digest,
                'point': self._point.checkpoint(), 'local_state': self._local['state'].cpu().numpy().copy(),
                'release_ring': self._local['ring'].cpu().numpy().copy()}

    def restore(self, snapshot):
        self._guard()
        if (type(snapshot) is not dict or set(snapshot) !=
                {'version', 'mode', 'config_digest', 'point', 'local_state', 'release_ring'} or
                type(snapshot['version']) is not int or snapshot['version'] != 1 or
                snapshot['mode'] != 'local_on_diagnostic' or snapshot['config_digest'] != self.config_digest):
            raise ValueError('Invalid local APL-on snapshot identity')
        state, ring = np.asarray(snapshot['local_state']), np.asarray(snapshot['release_ring'])
        if (state.dtype != np.float64 or state.shape != (self.k, 5) or ring.dtype != np.float64 or
                ring.shape != (self.slots, self.k) or not np.isfinite(state).all() or not np.isfinite(ring).all() or
                np.any(state < 0) or np.any(state[:, 3] > 1) or np.any(ring < 0) or np.any(ring > 1)):
            raise ValueError('Invalid local APL-on snapshot state')
        state, ring = state.copy(), ring.copy()
        self._point.restore(snapshot['point'])  # validates the whole point state before device mutation
        try:
            self._local['state'].copy_(_device(state)); self._local['ring'].copy_(_device(ring))
            self._local['failure'].zero_(); torch.cuda.synchronize()
            self._bridge.apl_local_bridge_destroy(self._bridge_handle); self._bridge_handle = ct.c_void_p()
            self._gather.apl_local_gather_destroy(self._gather_handle); self._gather_handle = ct.c_void_p()
            self._bind(self._point.tick)
            self._safe = self.checkpoint()
        except Exception:
            self._point._poisoned = True
            raise
