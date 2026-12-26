"""Versioned CPU observation path for the flight circuit.

The initial transition is from the pinned CombinedCPUReference. Both
projections below share this transition. The published historical reference
remains available to verify the flight implementation and archived runs.
"""

import numpy as np


class PreparedAPLRoute:
    """Reuse weight and target geometry from the bound CPU cutover."""

    def __init__(self, boundary, edge_weights):
        from apl_graph_routing import _finite

        self._finite = _finite
        self._original = boundary.route
        self._edge_weights = edge_weights
        self._node_count = boundary.node_count
        self._source_pre = boundary.source_pre
        self._forest_ids = frozenset(boundary.forests)
        self._groups = tuple(
            (index, boundary.group_rows[(index, 'pre')], boundary.group_rows[(index, 'post')],
             boundary.projected[(index, 'post')].scatter)
            for index in boundary.forests
        )
        rows = boundary.row_edge
        self._contact_weight = edge_weights[rows] / boundary.edge_count[rows]
        self._point_rows = ~np.isin(boundary.source_post, list(boundary.forests))
        self._point_targets = boundary.source_post[self._point_rows]
        for value in (self._contact_weight, self._point_rows, self._point_targets):
            value.setflags(write=False)

    def __call__(self, node_activity, local_pre_activity, edge_weight):
        if edge_weight is not self._edge_weights:
            return self._original(node_activity, local_pre_activity, edge_weight)
        node_activity = self._finite(node_activity, self._node_count, 'node activity')
        if not isinstance(local_pre_activity, dict) or local_pre_activity.keys() != self._forest_ids:
            raise ValueError('Missing or extra local source activities')
        signal = node_activity[self._source_pre]
        for index, pre_rows, _, _ in self._groups:
            signal[pre_rows] = self._finite(local_pre_activity[index], len(pre_rows), 'local source activity')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            try:
                contribution = self._contact_weight * signal
            except FloatingPointError as exc:
                raise ValueError('Nonfinite contact contribution') from exc
        graph = np.bincount(self._point_targets, weights=contribution[self._point_rows], minlength=self._node_count)
        membrane = {index: scatter(contribution[post_rows]) for index, _, post_rows, scatter in self._groups}
        if not np.all(np.isfinite(graph)) or any(not np.all(np.isfinite(v)) for v in membrane.values()):
            raise ValueError('Nonfinite target sum')
        return graph, membrane


def _point_indices(indices, count):
    raw = np.asarray(indices)
    if (raw.ndim != 1 or (raw.size and raw.dtype.kind not in 'iu')
            or np.any(raw < 0) or np.any(raw >= count)):
        raise ValueError('invalid CPU observation indices')
    return raw.astype(np.intp, copy=True)


class ResidentCPUObservation:
    """Supply the current flight tick to a compatible combined CPU owner."""

    def step(self, point_drive_mv, apl_external_pa, induction, *, graded_point=None, observe_nodes=None):
        """Advance once and return full diagnostics or the selected point arrays."""
        nodes = None if observe_nodes is None else _point_indices(observe_nodes, self.boundary.node_count)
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
        membrane = getattr(self, 'joint_membrane', None)
        point = allowed
        if membrane is not None:
            target = membrane.target
            point = allowed.copy()
            point[target] = False
            if allowed[target]:
                voltage[target] = membrane.step(voltage[target], synapse[target])
        voltage[point] = self.rest + self.a * (voltage[point] - self.rest) + self.c * synapse[point]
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
                any(not np.isfinite(x).all() for x in av.values()) or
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
        if nodes is not None:
            return {'spikes': spikes[nodes].astype(np.uint8), 'point_voltage': voltage[nodes],
                    'point_synapse': synapse[nodes]}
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
