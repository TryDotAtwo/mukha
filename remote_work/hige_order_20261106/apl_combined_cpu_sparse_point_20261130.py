"""Exact sparse-event accumulation for the ordinary point part of the CPU tick."""
import numpy as np

from apl_combined_cpu_native_hines_20261130 import NativeHinesCPUReference


class BinaryPointRoute:
    """Visit only active source columns while retaining each target's CSR order."""

    def __init__(self, cutover):
        matrix = cutover.matrix
        if not matrix.has_canonical_format:
            raise ValueError('Sparse binary routing needs sorted and unique CSR source indices')
        columns = matrix.tocsc()
        self._data, self._targets, self._starts = columns.data, columns.indices, columns.indptr
        for array in (self._data, self._targets, self._starts):
            array.flags.writeable = False
        self._boundary = cutover.boundary
        self._edge_weights = cutover.edge_weights
        self._dense = cutover.route
        self._edge_limit = max(4096, len(self._data) // 8)
        self.path_counts = dict(empty=0, sparse=0, dense=0)

    @property
    def index_bytes(self):
        return self._data.nbytes + self._targets.nbytes + self._starts.nbytes

    def __call__(self, activity, local_pre_activity):
        if (not isinstance(activity, np.ndarray) or activity.dtype != np.float64
                or activity.shape != (self._boundary.node_count,)):
            self.path_counts['dense'] += 1
            return self._dense(activity, local_pre_activity)
        active = np.flatnonzero(activity)
        if (active.size > 64 or np.any(activity[active] != 1.0)
                or np.sum(self._starts[active + 1] - self._starts[active], dtype=np.int64) > self._edge_limit):
            self.path_counts['dense'] += 1
            return self._dense(activity, local_pre_activity)
        graph, membrane = self._boundary.route(activity, local_pre_activity, self._edge_weights)
        # Bincount can return an integer zero vector with no non-APL contacts.
        graph = graph.astype(np.float64, copy=False)
        if not active.size:
            # A raw CSR row starts at +0. Preserve that addition at the boundary.
            self.path_counts['empty'] += 1
            graph += 0.0
        else:
            self.path_counts['sparse'] += 1
            ordinary = np.zeros_like(graph)
            # Every row in the original CSR has increasing unique source indices.
            # Multiplication by binary 1 is exact and +0/−0 terms cannot change
            # an FP64 round-to-nearest sum accumulated starting from +0.
            for source in active:
                first, last = self._starts[source:source + 2]
                np.add.at(ordinary, self._targets[first:last], self._data[first:last])
            graph += ordinary
        if not np.isfinite(graph).all():
            raise ValueError('Nonfinite routed graph output')
        return graph, membrane


class SparsePointCPUReference(NativeHinesCPUReference):
    """Use the original tick and checkpoint with one bound routing strategy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.point_route = BinaryPointRoute(self.cutover)
        # Preserve the bound cutover object and all of its configuration arrays.
        self.cutover.route = self.point_route
