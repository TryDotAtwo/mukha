"""Selected-readout execution for the existing partial-contact CUDA owners.

This is an unchecked runtime candidate. Its numerical and physiological scope
must be established separately; the diagnostic owners remain available.
"""
import ctypes as ct

import numpy as np
import torch

from apl_cuda_forest_free_off_20261122 import RESERVE, _reserve


class ResidentCircuit:
    """A single owned stream, explicit absolute tick and optional observations."""

    def __init__(self, owner, *, apl_enabled):
        if type(apl_enabled) is not bool:
            raise ValueError('APL mode must be a boolean')
        owner._guard()
        point = owner._point
        if bool(hasattr(point, '_router') and hasattr(point, '_forest')) != apl_enabled:
            raise ValueError('APL mode does not match the owner')
        self.owner, self.apl_enabled = owner, apl_enabled

    @property
    def tick(self):
        self.owner._guard()
        return self.owner._point.tick

    def advance(self, start_tick, point_inputs, *, induction, forest_inputs=None,
                observe_nodes=(), observe_edges=()):
        owner, point = self.owner, self.owner._point
        owner._guard()
        # Check the caller's absolute tick before any upload or device mutation.
        if type(start_tick) is not int or start_tick != point.tick:
            raise ValueError(f'expected start tick {point.tick}, got {start_tick!r}')
        values = np.asarray(point_inputs)
        refractory = (point._reference.refractory if self.apl_enabled else point.refractory)
        if (type(induction) is not int or induction not in (0, 1) or
                values.dtype != np.float64 or values.ndim != 2 or
                not values.flags.c_contiguous or not 1 <= len(values) <= 4096 or
                values.shape[1] != owner.n or not np.isfinite(values).all() or
                start_tick < 0 or start_tick > (1 << 63) - 1 - owner.slots - refractory - len(values)):
            raise ValueError('invalid point input, induction or tick range')
        forest = None
        if self.apl_enabled:
            from apl_cuda_scaled_timed_20261122 import _component_call
            if np.any(values[:, list(point.apl)] != 0):
                raise ValueError('APL nodes cannot receive point input')
            if forest_inputs is not None:
                forest = np.asarray(forest_inputs)
                if (forest.dtype != np.float64 or not forest.flags.c_contiguous or
                        forest.shape != (len(values), point.f) or not np.isfinite(forest).all()):
                    raise ValueError('invalid APL input')
            point._reference._check_configuration()
        elif forest_inputs is not None:
            raise ValueError('APL input supplied while APL is off')
        def indices(value):
            raw = np.asarray(value)
            if raw.ndim != 1 or (raw.size and raw.dtype.kind not in ('i', 'u')):
                raise ValueError('observation indices must be integers')
            if raw.size and raw.dtype.kind == 'u' and np.any(raw > np.iinfo(np.int64).max):
                raise ValueError('observation index exceeds int64')
            return raw.astype(np.int64, copy=False)

        nodes, edges = indices(observe_nodes), indices(observe_edges)
        if (nodes.ndim != 1 or edges.ndim != 1 or
                np.any(nodes < 0) or np.any(nodes >= owner.n) or
                np.any(edges < 0) or np.any(edges >= owner.k)):
            raise ValueError('invalid observation indices')
        nbytes = values.nbytes + (0 if forest is None else forest.nbytes)
        nbytes += len(values) * (len(nodes) * 25 + len(edges) * 40) + (len(nodes) + len(edges)) * 8
        _reserve(int(nbytes + RESERVE), 'selected-readout runtime window')
        drive = torch.from_numpy(values).to(device='cuda', non_blocking=False)
        forest_device = (torch.from_numpy(forest).to(device='cuda', non_blocking=False)
                         if forest is not None else None)
        zero = torch.zeros(point.f if self.apl_enabled else 1, dtype=torch.float64, device='cuda')
        node_idx = torch.as_tensor(nodes, dtype=torch.int64, device='cuda')
        edge_idx = torch.as_tensor(edges, dtype=torch.int64, device='cuda')
        trace = {name: torch.empty((len(values), len(nodes)), dtype=dtype, device='cuda')
                 for name, dtype in (('point_voltage', torch.float64), ('point_synapse', torch.float64),
                                     ('spikes', torch.uint8), ('ready_at', torch.int64))}
        trace['local_state'] = torch.empty((len(values), len(edges), 5), dtype=torch.float64, device='cuda')
        point._stream.wait_stream(torch.cuda.current_stream())
        q, buffers = owner._local, point._buffers
        try:
            with torch.cuda.stream(point._stream):
                q['failure'].zero_()
                for offset in range(len(values)):
                    tick = start_tick + offset
                    input_apl = zero if forest_device is None else forest_device[offset]
                    point._launch('prepare', tick, input_apl)
                    error = ct.create_string_buffer(1024)
                    if owner._bridge.apl_local_bridge_enqueue(owner._bridge_handle, tick, induction,
                                                             error, len(error)):
                        raise RuntimeError('bridge: ' + error.value.decode(errors='replace'))
                    if self.apl_enabled:
                        _component_call(point._router, 'apl_route_enqueue_device')
                        _component_call(point._forest, 'apl_forest_enqueue_device')
                    else:
                        buffers['graph'].zero_()
                    if owner._gather.apl_local_gather_enqueue(owner._gather_handle, tick, error, len(error)):
                        raise RuntimeError('gather: ' + error.value.decode(errors='replace'))
                    point._launch('finish', tick, drive[offset])
                    if len(nodes):
                        for name, src in (('point_voltage', 'point_v'), ('point_synapse', 'point_g'),
                                          ('spikes', 'spikes'), ('ready_at', 'ready')):
                            trace[name][offset].copy_(buffers[src].index_select(0, node_idx))
                    if len(edges):
                        trace['local_state'][offset].copy_(q['state'].index_select(0, edge_idx))
            if self.apl_enabled:
                _component_call(point._forest, 'apl_forest_finish_device')
                _component_call(point._router, 'apl_route_finish_device')
            point._stream.synchronize()
            if int(q['failure'].cpu().numpy()[0]) != 0:
                raise RuntimeError('local device failure')
            result = {name: value.cpu().numpy() for name, value in trace.items()}
            if any(value.dtype.kind == 'f' and not np.isfinite(value).all() for value in result.values()):
                raise RuntimeError('nonfinite selected observation')
            point.tick = start_tick + len(values)
            return result
        except Exception:
            point._poisoned = True
            raise

    def checkpoint(self):
        return self.owner.checkpoint()

    def restore(self, snapshot):
        self.owner.restore(snapshot)

    def close(self):
        self.owner.close()
