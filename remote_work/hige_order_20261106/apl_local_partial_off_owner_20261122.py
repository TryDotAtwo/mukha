"""Unchecked partial-contact APL-off diagnostic, with explicit checkpoints.

The graph, APL-node list and contact-count source must be authenticated by the
caller. This is not a physiological model or an independently checked runtime.
"""
import copy
import ctypes as ct

import numpy as np
import torch

from apl_cuda_forest_free_off_20261122 import ForestFreeOffOwner, _device, _file_sha, _reserve, RESERVE
from apl_local_plastic_off_owner_20261122 import (
    BridgeBinding, GatherBinding, LocalPlasticOffOwner, _digest,
)
from apl_local_selection_v2_20261122 import selection_small, selection_full
from apl_partial_edge_partition_20261122 import partition


class LocalPartialOffSmall(LocalPlasticOffOwner):
    _selection = staticmethod(selection_small)

    def __init__(self, row, col, weight, sensory, params, *, counts, selected_contacts,
                 contact_unit, apl_nodes, graph_source_sha256, local_edge_ids, teacher,
                 group_ids, groups, timed_library, bridge_library, gather_library):
        values = self._selection(row, col, weight, sensory, params, graph_source_sha256,
                                 local_edge_ids, teacher, group_ids, groups)
        (row, col, weight, sensory, p, ids, rows, _, _, pre, teacher,
         gids, groups, coefficients, h) = values
        parts = partition(row, col, weight, counts, ids, selected_contacts, teacher, apl_nodes, contact_unit)
        if not np.array_equal(parts['pre'], pre) or not np.array_equal(parts['teacher'], teacher):
            raise ValueError('Local edge ownership mismatch')
        local_weight, ordinary = parts['local_weight'], parts['ordinary_weight']
        self._bridge_handle, self._gather_handle = ct.c_void_p(), ct.c_void_p()
        self._closed = False
        self._point = ForestFreeOffOwner(row, col, ordinary, sensory, p,
            graph_source_sha256=graph_source_sha256, timed_library=timed_library)
        try:
            self.n, self.k, self.slots, self.delay = len(sensory), len(ids), p['delay'] + 1, p['delay']
            self._groups, self._dt = len(groups), h
            self.config_digest = _digest(self._point.config_digest, graph_source_sha256,
                _file_sha(bridge_library), _file_sha(gather_library),
                [('original_weight', weight), ('counts', counts), ('local_edge_ids', ids),
                 ('selected_contacts', parts['selected_contacts']), ('apl_nodes', apl_nodes),
                 ('contact_unit', np.array([contact_unit], np.float64)), ('local_rows', rows),
                 ('local_weight', local_weight), ('pre', pre), ('teacher', teacher),
                 ('group_ids', gids), ('groups', groups), ('coefficients', coefficients)])
            complete = parts['selected_contacts'] == parts['total_contacts']
            self.edge_accounting = {'original_pairs': len(weight), 'selected_pairs': len(ids),
                'partial_pairs': int(np.count_nonzero(~complete)), 'full_pairs': int(np.count_nonzero(complete)),
                'selected_contacts': int(parts['selected_contacts'].sum()), 'aggregate_partition_complete': True}
            amount = (groups.nbytes + coefficients.nbytes + gids.nbytes + pre.nbytes + teacher.nbytes +
                      rows.nbytes + local_weight.nbytes + self.k * 40 + self.slots * self.k * 8 + 4 + RESERVE)
            _reserve(int(amount), 'partial local APL-off configuration')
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
                create = getattr(lib, prefix + '_create')
                create.argtypes = [ct.POINTER(binding), ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_size_t]
                create.restype = ct.c_int
                getattr(lib, prefix + '_destroy').argtypes = [ct.c_void_p]
            self._bridge.apl_local_bridge_enqueue.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int, ct.c_void_p, ct.c_size_t]
            self._bridge.apl_local_bridge_enqueue.restype = ct.c_int
            self._gather.apl_local_gather_enqueue.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_size_t]
            self._gather.apl_local_gather_enqueue.restype = ct.c_int
            torch.cuda.synchronize()
            self._bind(0)
            self.checkpoint()
        except Exception:
            self.close()
            raise

    def checkpoint(self):
        snapshot = super().checkpoint()
        # Record only explicit snapshots; a failed window retains the previous one.
        self._safe = copy.deepcopy(snapshot)
        return snapshot

    def advance(self, point_inputs, induction):
        self._guard()
        inputs = np.asarray(point_inputs)
        if (type(induction) is not int or induction not in (0, 1) or inputs.dtype != np.float64 or
                inputs.ndim != 2 or not 1 <= len(inputs) <= 4096 or inputs.shape[1] != self.n or
                not np.isfinite(inputs).all() or
                self._point.tick > (1 << 63) - self.slots - self._point.refractory - len(inputs) - 1):
            raise ValueError('Invalid local input or induction')
        amount = int(len(inputs) * (self.n * (41 + self.slots) + self.k * (40 + self.slots * 8)) + RESERVE)
        _reserve(amount, 'partial local diagnostic window')
        drive, zero = _device(inputs), _device(np.zeros(1))
        trace = {name: torch.empty((len(inputs), self.n), dtype=dtype, device='cuda') for name, dtype in (
            ('point_voltage', torch.float64), ('point_synapse', torch.float64), ('spikes', torch.uint8),
            ('ready_at', torch.int64), ('graph', torch.float64))}
        trace['point_ring'] = torch.empty((len(inputs), self.slots, self.n), dtype=torch.uint8, device='cuda')
        trace['local_state'] = torch.empty((len(inputs), self.k, 5), dtype=torch.float64, device='cuda')
        trace['release_ring'] = torch.empty((len(inputs), self.slots, self.k), dtype=torch.float64, device='cuda')
        torch.cuda.synchronize()
        p, q = self._point, self._local
        try:
            with torch.cuda.stream(p._stream):
                q['failure'].zero_()
                for offset in range(len(inputs)):
                    tick = p.tick + offset
                    p._launch('prepare', tick, zero)
                    error = ct.create_string_buffer(1024)
                    if self._bridge.apl_local_bridge_enqueue(self._bridge_handle, tick, induction, error, len(error)):
                        raise RuntimeError('bridge: ' + error.value.decode())
                    p._buffers['graph'].zero_()
                    if self._gather.apl_local_gather_enqueue(self._gather_handle, tick, error, len(error)):
                        raise RuntimeError('gather: ' + error.value.decode())
                    p._launch('finish', tick, drive[offset])
                    for name, value in (('point_voltage', p._buffers['point_v']), ('point_synapse', p._buffers['point_g']),
                        ('spikes', p._buffers['spikes']), ('ready_at', p._buffers['ready']), ('graph', p._buffers['graph']),
                        ('point_ring', p._buffers['point_ring']), ('local_state', q['state']), ('release_ring', q['ring'])):
                        trace[name][offset].copy_(value)
            p._stream.synchronize()
            if int(q['failure'].cpu().numpy()[0]) != 0:
                raise RuntimeError('local device failure')
            result = {name: value.cpu().numpy().copy() for name, value in trace.items()}
            if any(x.dtype.kind == 'f' and not np.isfinite(x).all() for x in result.values()):
                raise RuntimeError('nonfinite local result')
            p.tick += len(inputs)
            return result
        except Exception:
            p._poisoned = True
            raise


class LocalPartialOffFull(LocalPartialOffSmall):
    """Full pinned geometry only; still an unchecked diagnostic."""
    _selection = staticmethod(selection_full)
