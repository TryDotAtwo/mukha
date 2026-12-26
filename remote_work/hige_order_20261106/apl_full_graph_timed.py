"""Hypothesis-labeled timed CPU reference for point cells and APL forests."""
import copy
import hashlib
import json
import math

import numpy as np

from apl_full_graph_cutover import FullGraphCutover


class TimedFullGraphReference:
    """Delayed scalar spikes and contact-specific graded release on a graph.

    This reference uses arbitrary current conversion and a hypothetical clipped
    release law. It is not an accepted physiological or production GPU model.
    """

    def __init__(self, cutover, *, dt_ms, tau_m_ms, tau_s_ms, rest_mv, threshold_mv,
                 reset_mv, delay_ticks, refractory_ticks, apl_rest_mv, apl_cap_pf,
                 apl_leak_ns, apl_input_pa_per_unit, apl_release_span_mv):
        if not isinstance(cutover, FullGraphCutover):
            raise ValueError('Expected a validated complete graph cutover')
        values = [dt_ms, tau_m_ms, tau_s_ms, rest_mv, threshold_mv, reset_mv,
                  apl_input_pa_per_unit, apl_release_span_mv]
        try:
            dt, tm, ts, rest, threshold, reset, pa, span = map(float, values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid model parameter') from exc
        if (not all(math.isfinite(x) for x in (dt, tm, ts, rest, threshold, reset, pa, span)) or
                dt <= 0. or tm <= 0. or ts <= 0. or threshold <= reset or pa <= 0. or span <= 0. or
                type(delay_ticks) is not int or delay_ticks < 1 or
                type(refractory_ticks) is not int or refractory_ticks < 1):
            raise ValueError('Invalid model parameter')
        self.cutover = copy.deepcopy(cutover)
        self.boundary = self.cutover.boundary
        self.apl = tuple(sorted(self.boundary.forests))
        if any(not isinstance(value, dict) or set(value) != set(self.apl)
               for value in (apl_rest_mv, apl_cap_pf, apl_leak_ns)):
            raise ValueError('Missing or extra APL parameters')
        self.dt, self.tm, self.ts, self.rest = dt, tm, ts, rest
        self.threshold, self.reset, self.pa, self.span = threshold, reset, pa, span
        self.delay, self.refractory = delay_ticks, refractory_ticks
        self.apl_rest, self.cap, self.leak = {}, {}, {}
        for i in self.apl:
            try:
                self.apl_rest[i] = float(apl_rest_mv[i])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError('Invalid APL rest potential') from exc
            forest = self.boundary.forests[i]
            self.cap[i] = forest._vector(apl_cap_pf[i], 'APL capacitance').copy()
            self.leak[i] = forest._vector(apl_leak_ns[i], 'APL leak').copy()
            if (not math.isfinite(self.apl_rest[i]) or np.any(self.cap[i] <= 0.) or
                    np.any(self.leak[i] < 0.)):
                raise ValueError('Invalid APL physical parameters')
        self.a, self.b = math.exp(-dt / tm), math.exp(-dt / ts)
        z = (dt / tm) * ((tm - ts) / ts)
        if abs(z) < 1e-4:
            self.c = self.a * (dt / tm) * (1. if z == 0. else -math.expm1(-z) / z)
        else:
            self.c = (self.a - self.b) * ts / (tm - ts)
        self.graded_factor = -math.expm1(-dt / ts)
        self.ordinary = np.ones(self.boundary.node_count, dtype=bool)
        self.ordinary[list(self.apl)] = False
        self.config_digest = self._signature()
        n, slots = self.boundary.node_count, self.delay + 1
        self.tick = 0
        self.point_voltage = np.full(n, rest, dtype=np.float64)
        self.point_synapse = np.zeros(n, dtype=np.float64)
        self.ready_at = np.zeros(n, dtype=np.int64)
        self.point_ring = np.zeros((slots, n), dtype=bool)
        self.apl_voltage = {i: np.full(self.boundary.forests[i].n, self.apl_rest[i], dtype=np.float64)
                            for i in self.apl}
        self.apl_synapse = {i: np.zeros(self.boundary.forests[i].n, dtype=np.float64) for i in self.apl}
        self.local_ring = {i: np.zeros((slots, len(self.boundary.group_rows[(i, 'pre')])), dtype=np.float64)
                           for i in self.apl}

    def _signature(self):
        parameters = {'dt': self.dt, 'tm': self.tm, 'ts': self.ts, 'rest': self.rest,
                      'threshold': self.threshold, 'reset': self.reset, 'pa': self.pa, 'span': self.span,
                      'delay': self.delay, 'refractory': self.refractory, 'apl': self.apl,
                      'apl_rest': self.apl_rest, 'a': self.a, 'b': self.b, 'c': self.c,
                      'graded_factor': self.graded_factor, 'matrix_shape': self.cutover.matrix.shape,
                      'semantics': 'point-integrate-finish-apl-start-sample-delayed-contact-v1'}
        digest = hashlib.sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode('utf8'))

        def add(name, value):
            a = np.ascontiguousarray(value)
            digest.update(json.dumps([name, a.dtype.str, a.shape], separators=(',', ':')).encode('utf8'))
            digest.update(memoryview(a).cast('B'))

        b = self.boundary
        for name, value in (('matrix_data', self.cutover.matrix.data),
                            ('matrix_indptr', self.cutover.matrix.indptr),
                            ('matrix_indices', self.cutover.matrix.indices),
                            ('edge_weights', self.cutover.edge_weights), ('ordinary', self.ordinary)):
            add(name, value)
        for name in ('edge_id', 'edge_pre', 'edge_post', 'edge_count', 'source_row',
                     'source_pre', 'source_post', 'row_edge'):
            add(name, getattr(b, name))
        for i in self.apl:
            forest = b.forests[i]
            for name, value in (('parent', forest.parent), ('axial', forest.axial),
                                ('order', forest.order), ('cap', self.cap[i]), ('leak', self.leak[i])):
                add(f'{i}_{name}', value)
            for side in ('pre', 'post'):
                projection = b.projected[(i, side)]
                for name, value in (('rows', b.group_rows[(i, side)]), ('parent', projection.parent),
                                    ('child', projection.child), ('fraction', projection.fraction)):
                    add(f'{i}_{side}_{name}', value)
        return digest.hexdigest()

    def _check_configuration(self):
        try:
            if (self.cutover.boundary is not self.boundary or tuple(sorted(self.boundary.forests)) != self.apl or
                    self._signature() != self.config_digest):
                raise ValueError('Configuration changed')
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError('Configuration changed') from exc

    def checkpoint(self):
        self._check_configuration()
        return {'version': 1, 'config_digest': self.config_digest, 'tick': self.tick,
                'point_voltage': self.point_voltage.copy(), 'point_synapse': self.point_synapse.copy(),
                'ready_at': self.ready_at.copy(), 'point_ring': self.point_ring.copy(),
                'apl_voltage': {i: a.copy() for i, a in self.apl_voltage.items()},
                'apl_synapse': {i: a.copy() for i, a in self.apl_synapse.items()},
                'local_ring': {i: a.copy() for i, a in self.local_ring.items()}}

    def restore(self, state):
        self._check_configuration()
        keys = {'version', 'config_digest', 'tick', 'point_voltage', 'point_synapse', 'ready_at',
                'point_ring', 'apl_voltage', 'apl_synapse', 'local_ring'}
        if (not isinstance(state, dict) or set(state) != keys or state['version'] != 1 or
                state['config_digest'] != self.config_digest or type(state['tick']) is not int or state['tick'] < 0):
            raise ValueError('Incompatible checkpoint metadata')
        n, slots = self.boundary.node_count, self.delay + 1

        def get(value, dtype, shape, label):
            raw = np.asarray(value)
            if raw.dtype != np.dtype(dtype) or raw.shape != shape:
                raise ValueError('Invalid checkpoint ' + label)
            if raw.dtype.kind == 'f' and not np.isfinite(raw).all():
                raise ValueError('Nonfinite checkpoint ' + label)
            return raw.copy()

        pv = get(state['point_voltage'], 'float64', (n,), 'point voltage')
        pg = get(state['point_synapse'], 'float64', (n,), 'point synapse')
        ready = get(state['ready_at'], 'int64', (n,), 'refractory state')
        ring = get(state['point_ring'], 'bool', (slots, n), 'point ring')
        if (np.any(ready < 0) or np.any(pv[list(self.apl)] != self.rest) or
                np.any(pg[list(self.apl)] != 0.) or np.any(ready[list(self.apl)] != 0) or
                np.any(ring[:, list(self.apl)])):
            raise ValueError('Invalid checkpoint APL point-cell placeholder')
        av, ag, lr = {}, {}, {}
        for name in ('apl_voltage', 'apl_synapse', 'local_ring'):
            if not isinstance(state[name], dict) or set(state[name]) != set(self.apl):
                raise ValueError('Invalid checkpoint APL keys')
        for i in self.apl:
            nodes = self.boundary.forests[i].n
            contacts = len(self.boundary.group_rows[(i, 'pre')])
            av[i] = get(state['apl_voltage'][i], 'float64', (nodes,), 'APL voltage')
            ag[i] = get(state['apl_synapse'][i], 'float64', (nodes,), 'APL synapse')
            lr[i] = get(state['local_ring'][i], 'float64', (slots, contacts), 'local ring')
            if np.any(lr[i] < 0.) or np.any(lr[i] > self.graded_factor):
                raise ValueError('Out-of-range checkpoint graded release')
        self.tick = state['tick']
        self.point_voltage, self.point_synapse, self.ready_at, self.point_ring = pv, pg, ready, ring
        self.apl_voltage, self.apl_synapse, self.local_ring = av, ag, lr

    def step(self, point_drive_mv, apl_external_pa):
        self._check_configuration()
        try:
            drive = np.asarray(point_drive_mv, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid point drive') from exc
        if (drive.shape != (self.boundary.node_count,) or not np.isfinite(drive).all() or
                np.any(drive[list(self.apl)] != 0.)):
            raise ValueError('Invalid point drive')
        if not isinstance(apl_external_pa, dict) or set(apl_external_pa) != set(self.apl):
            raise ValueError('Missing or extra APL external current')
        external = {i: self.boundary.forests[i]._vector(apl_external_pa[i], 'APL external current')
                    for i in self.apl}
        slots = self.delay + 1
        slot, old = self.tick % slots, (self.tick + slots - self.delay) % slots
        arrived_point = self.point_ring[old].copy()
        arrived_local = {i: self.local_ring[i][old].copy() for i in self.apl}
        sampled = self.boundary.sample(self.apl_voltage)
        emitted_local = {i: np.clip((sampled[i] - self.apl_rest[i]) / self.span, 0., 1.) * self.graded_factor
                         for i in self.apl}
        allowed = self.ordinary & (self.tick >= self.ready_at)
        voltage, synapse = self.point_voltage.copy(), self.point_synapse.copy()
        voltage[allowed] = self.rest + self.a * (voltage[allowed] - self.rest) + self.c * synapse[allowed]
        synapse[allowed] *= self.b
        spikes = allowed & (voltage > self.threshold)
        graph, membrane = self.cutover.route(arrived_point.astype(np.float64), arrived_local)
        apl_voltage, apl_synapse = {}, {}
        for i in self.apl:
            forest = self.boundary.forests[i]
            apl_voltage[i] = forest.step(self.apl_voltage[i], self.cap[i], self.leak[i], self.apl_rest[i],
                                         self.apl_synapse[i] * self.pa + external[i], 0., 0., self.dt)
            apl_synapse[i] = self.b * self.apl_synapse[i] + membrane[i]
        synapse[allowed] += graph[allowed]
        voltage[allowed] += drive[allowed]
        ready = self.ready_at.copy()
        voltage[spikes] = self.reset
        synapse[spikes] = 0.
        ready[spikes] = self.tick + self.refractory
        if (not np.isfinite(voltage).all() or not np.isfinite(synapse).all() or
                any(not np.isfinite(x).all() for x in apl_synapse.values())):
            raise ValueError('Nonfinite next state')
        self.point_ring[slot] = spikes
        for i in self.apl:
            self.local_ring[i][slot] = emitted_local[i]
        self.point_voltage, self.point_synapse, self.ready_at = voltage, synapse, ready
        self.apl_voltage, self.apl_synapse = apl_voltage, apl_synapse
        self.tick += 1
        return {'spikes': spikes.copy(), 'arrived_point': arrived_point,
                'arrived_local': arrived_local, 'emitted_local': {i: x.copy() for i, x in emitted_local.items()}}
