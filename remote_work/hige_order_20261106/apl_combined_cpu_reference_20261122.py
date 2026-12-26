"""Bounded CPU reference for partial local pairs and an APL contact boundary.

The caller authenticates the original graph and inputs. This is an engineering
reference for hypothetical equations, not a checked runtime or physiology.
"""
import hashlib
import json
import math
import re

import numpy as np

from apl_full_graph_cutover import FullGraphCutover
from apl_full_graph_timed_v3 import TimedFullGraphReferenceV3, _immutable
from apl_partial_edge_partition_20261122 import partition


def _convolution(rate, decay, step):
    z = (rate - decay) * step
    return (math.exp(-decay * step) * step * (1 - z/2 + z*z/6) if abs(z) < 1e-8 else
            math.exp(-decay * step) * (-math.expm1(-z)) / (rate - decay))


class CombinedCPUReference(TimedFullGraphReferenceV3):
    """One ordinary point state, APL forest state, and local release queue."""
    def __init__(self, row, col, counts, weight, boundary, *, sensory_mask, graph_source_sha256,
                 local_edge_ids, selected_contacts, contact_unit, teacher, group_ids, groups, **params):
        if type(graph_source_sha256) is not str or re.fullmatch(r'[0-9a-f]{64}', graph_source_sha256) is None:
            raise ValueError('Invalid graph identity')
        apl = np.asarray(sorted(boundary.forests), dtype=np.int64)
        parts = partition(row, col, weight, counts, local_edge_ids, selected_contacts, teacher, apl, contact_unit)
        gid, group = np.asarray(group_ids), np.asarray(groups)
        k = len(parts['edge_ids'])
        if (gid.shape != (k,) or gid.dtype.kind not in 'iu' or np.any(gid < 0) or
                group.ndim != 2 or group.shape[1:] != (7,) or not 1 <= len(group) <= 65536 or
                group.dtype.kind not in 'fiu' or np.any(gid >= len(group))):
            raise ValueError('Invalid groups')
        group = np.asarray(group, dtype=np.float64)
        if (not np.isfinite(group).all() or np.any(group[:, :4] <= 0) or np.any(group[:, 4] <= 0) or
                np.any(group[:, 4] >= 1) or np.any(group[:, 5:] < 0)):
            raise ValueError('Invalid local parameters')
        cutover = FullGraphCutover(row, col, counts, parts['ordinary_weight'], boundary)
        if np.intersect1d(parts['edge_ids'], cutover.boundary.edge_id).size:
            raise ValueError('Local/APL ownership overlap')
        super().__init__(cutover, sensory_mask=sensory_mask, **params)
        self.graph_source_sha256 = graph_source_sha256
        self.local_edge_ids = _immutable(parts['edge_ids'].astype(np.int64))
        self.local_selected = _immutable(parts['selected_contacts'].astype(np.int64))
        self.local_total = _immutable(parts['total_contacts'].astype(np.int64))
        self.local_pre = _immutable(parts['pre'].astype(np.int64))
        self.local_post = _immutable(parts['post'].astype(np.int64))
        self.local_teacher = _immutable(parts['teacher'].astype(np.int64))
        self.local_weight = _immutable(parts['local_weight'].astype(np.float64))
        self.local_group_ids = _immutable(gid.astype(np.int64))
        self.local_groups = _immutable(group)
        self.contact_unit = float(contact_unit)
        self.local_step = self.dt / 1000.
        if not math.isfinite(self.local_step) or self.local_step <= 0 or not np.isfinite(group[:, 6] / self.local_step).all():
            raise ValueError('Invalid local time step')
        coefficients = []
        for tx, tc, tm, tr, _, _, _ in group:
            h = self.local_step
            coefficients.append((math.exp(-h/tx), math.exp(-h/tc), math.exp(-h/tm), math.exp(-h/tr),
                -math.expm1(-h/tc), _convolution(1/tx, 1/tm, h), _convolution(1/tx+1/tc, 1/tm, h)))
        self.local_coefficients = _immutable(np.asarray(coefficients, dtype=np.float64))
        self._combined_digest = self._combined_signature()
        self.local_state = np.zeros((k, 5), dtype=np.float64)
        self.local_state[:, 3] = 1.
        self.release_ring = np.zeros((self.delay + 1, k), dtype=np.float64)

    def _combined_signature(self):
        digest = hashlib.sha256(json.dumps({'schema': 'combined-cpu-reference-v1', 'point': self.config_digest,
            'graph': self.graph_source_sha256, 'contact_unit': self.contact_unit, 'step': self.local_step},
            sort_keys=True, allow_nan=False, separators=(',', ':')).encode())
        for name in ('local_edge_ids', 'local_selected', 'local_total', 'local_pre', 'local_post', 'local_teacher',
                     'local_weight', 'local_group_ids', 'local_groups', 'local_coefficients'):
            array = getattr(self, name)
            if not isinstance(array, np.ndarray) or array.flags.writeable or array.dtype.hasobject:
                raise ValueError('Local configuration is not immutable: ' + name)
            digest.update(json.dumps([name, array.dtype.str, array.shape], separators=(',', ':')).encode())
            digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
        return digest.hexdigest()

    def _check_combined(self):
        self._check_configuration()
        if self._combined_signature() != self._combined_digest:
            raise ValueError('Combined configuration changed')

    def checkpoint(self):
        self._check_combined()
        return {'version': 1, 'mode': 'combined_cpu_reference', 'config_digest': self._combined_digest,
                'point': super().checkpoint(), 'local_state': self.local_state.copy(),
                'release_ring': self.release_ring.copy()}

    def restore(self, state):
        self._check_combined()
        if (type(state) is not dict or set(state) !=
                {'version', 'mode', 'config_digest', 'point', 'local_state', 'release_ring'} or
                type(state['version']) is not int or state['version'] != 1 or
                state['mode'] != 'combined_cpu_reference' or state['config_digest'] != self._combined_digest):
            raise ValueError('Incompatible combined checkpoint')
        local, ring = np.asarray(state['local_state']), np.asarray(state['release_ring'])
        k = len(self.local_edge_ids)
        if (local.dtype != np.float64 or local.shape != (k, 5) or ring.dtype != np.float64 or
                ring.shape != (self.delay + 1, k) or not np.isfinite(local).all() or
                not np.isfinite(ring).all() or np.any(local < 0) or np.any(local[:, 3] > 1) or
                np.any(ring < 0) or np.any(ring > 1)):
            raise ValueError('Invalid combined local state')
        local, ring = local.copy(), ring.copy()
        super().restore(state['point'])
        self.local_state, self.release_ring = local, ring

    def step(self, point_drive_mv, apl_external_pa, induction, *, graded_point=None):
        self._check_combined()
        if type(induction) is not int or induction not in (0, 1):
            raise ValueError('Invalid induction flag')
        drive = np.asarray(point_drive_mv, dtype=np.float64)
        if (drive.shape != (self.boundary.node_count,) or not np.isfinite(drive).all() or
                np.any(drive[list(self.apl)] != 0)):
            raise ValueError('Invalid point input')
        if type(apl_external_pa) is not dict or set(apl_external_pa) != set(self.apl):
            raise ValueError('Invalid forest input')
        external = {i: self.boundary.forests[i]._vector(apl_external_pa[i], 'APL external current') for i in self.apl}
        if any(not np.isfinite(x).all() for x in external.values()):
            raise ValueError('Nonfinite forest input')
        t, slots = self.tick, self.delay + 1
        slot, old = t % slots, (t + slots - self.delay) % slots
        arrived_point = self.point_ring[old].copy()
        arrived_local = {i: self.local_ring[i][old].copy() for i in self.apl}
        sampled = self.boundary.sample(self.apl_voltage)
        emitted = {i: np.clip((sampled[i] - self.apl_rest[i]) / self.span, 0., 1.) * self.graded_factor
                   for i in self.apl}
        allowed = self.ordinary & (t >= self.ready_at)
        voltage, synapse = self.point_voltage.copy(), self.point_synapse.copy()
        voltage[allowed] = self.rest + self.a * (voltage[allowed] - self.rest) + self.c * synapse[allowed]
        synapse[allowed] *= self.b
        spikes = allowed & (voltage > self.threshold)
        graph, membrane = self.cutover.route(arrived_point.astype(np.float64), arrived_local)
        np.add.at(graph, self.local_post, self.local_weight * self.release_ring[old])
        forest_input = {i: self.apl_synapse[i] * self.pa + external[i] for i in self.apl}
        av, ag = {}, {}
        for i in self.apl:
            forest = self.boundary.forests[i]
            av[i] = forest.step(self.apl_voltage[i], self.cap[i], self.leak[i], self.apl_rest[i],
                                forest_input[i], 0., 0., self.dt)
            ag[i] = self.b * self.apl_synapse[i] + membrane[i]
        synapse[allowed] += graph[allowed]
        voltage[allowed] += drive[allowed]
        if graded_point is not None:
            graded_point(t, voltage, allowed)
        ready = self.ready_at.copy()
        voltage[spikes] = self.reset
        synapse[spikes] = 0.
        ready[spikes] = t + self.refractory
        ready[spikes & self.sensory] = t
        local = self.local_state.copy()
        group, coeff = self.local_groups[self.local_group_ids], self.local_coefficients[self.local_group_ids]
        if t:
            exposure = local[:, 0] * (local[:, 1] * coeff[:, 6] + local[:, 4] * (coeff[:, 5] - coeff[:, 6]))
            local[:, 2] = local[:, 2] * coeff[:, 2] + (group[:, 5] * exposure if induction else 0.)
            local[:, 0] *= coeff[:, 0]
            local[:, 1] = local[:, 1] * coeff[:, 1] + local[:, 4] * coeff[:, 4]
            local[:, 3] = 1 - (1 - local[:, 3]) * coeff[:, 3]
        pre = spikes[self.local_pre].astype(np.float64)
        teacher = spikes[self.local_teacher].astype(np.float64)
        release = pre * group[:, 4] * np.exp(-local[:, 2]) * local[:, 3]
        local[:, 3] -= release
        local[:, 0] += pre
        local[:, 4] = group[:, 6] / self.local_step * teacher
        released = release / group[:, 4]
        if (not np.isfinite(voltage).all() or not np.isfinite(synapse).all() or not np.isfinite(graph).all() or
                any(not np.isfinite(x).all() for x in av.values()) or any(not np.isfinite(x).all() for x in ag.values()) or
                not np.isfinite(local).all() or np.any(local < 0) or np.any(local[:, 3] > 1) or
                not np.isfinite(released).all() or np.any(released < 0) or np.any(released > 1)):
            raise ValueError('Nonfinite or invalid next state')
        self.point_ring[slot] = spikes
        for i in self.apl:
            self.local_ring[i][slot] = emitted[i]
        self.release_ring[slot] = released
        self.point_voltage, self.point_synapse, self.ready_at = voltage, synapse, ready
        self.apl_voltage, self.apl_synapse, self.local_state = av, ag, local
        self.tick += 1
        return {'arrived_point': arrived_point.astype(np.float64),
                'arrived_local': np.concatenate([arrived_local[i] for i in self.apl]),
                'spikes': spikes.astype(np.uint8), 'emitted_local': np.concatenate([emitted[i] for i in self.apl]),
                'graph': graph.copy(), 'membrane': np.concatenate([membrane[i] for i in self.apl]),
                'forest_input': np.concatenate([forest_input[i] for i in self.apl]),
                'point_voltage': voltage.copy(), 'point_synapse': synapse.copy(), 'ready_at': ready.copy(),
                'apl_voltage': np.concatenate([av[i] for i in self.apl]),
                'apl_synapse': np.concatenate([ag[i] for i in self.apl]),
                'point_ring': self.point_ring.astype(np.uint8),
                'apl_ring': np.concatenate([self.local_ring[i] for i in self.apl], axis=1),
                'local_state': self.local_state.copy(), 'release_ring': self.release_ring.copy()}
