"""CPU reference for replacing APL-incident CSR edges with contact routing.

The signals and weights are abstract. This is neither a neuronal time step nor
a GPU implementation and does not calibrate synaptic physiology.
"""
import copy

import numpy as np
from scipy import sparse

from apl_graph_routing import Boundary


class FullGraphCutover:
    """Replace every APL-incident graph edge exactly once in a post-row CSR."""

    def __init__(self, indptr, indices, contact_counts, weights, boundary):
        if not isinstance(boundary, Boundary):
            raise ValueError('Expected a validated contact boundary')
        n = boundary.node_count
        row, col, counts = (np.asarray(value) for value in (indptr, indices, contact_counts))
        if (row.ndim != 1 or row.dtype.kind not in 'iu' or row.shape != (n + 1,) or
                col.ndim != 1 or col.dtype.kind not in 'iu' or
                counts.shape != col.shape or counts.dtype.kind not in 'iu' or
                row[0] != 0 or row[-1] != len(col) or np.any(row[1:] < row[:-1]) or
                np.any(col >= n) or (col.dtype.kind == 'i' and np.any(col < 0)) or
                np.any(counts <= 0)):
            raise ValueError('Invalid CSR graph')
        try:
            value = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid CSR weights') from exc
        if value.shape != col.shape or not np.isfinite(value).all():
            raise ValueError('Invalid CSR weights')
        edge = np.asarray(boundary.edge_id)
        if (edge.ndim != 1 or edge.dtype.kind not in 'iu' or not len(edge) or
                np.any(edge < 0) or np.any(edge >= len(col)) or
                len(np.unique(edge)) != len(edge)):
            raise ValueError('Invalid or duplicate boundary edge id')
        edge = edge.astype(np.int64, copy=False)
        apl = np.array(sorted(boundary.forests), dtype=np.int64)
        is_boundary = np.isin(col, apl)
        for node in apl:
            is_boundary[int(row[node]):int(row[node + 1])] = True
        required = np.flatnonzero(is_boundary)
        if not np.array_equal(np.sort(edge), required):
            raise ValueError('Boundary does not cover precisely the APL-incident CSR edges')
        post = np.searchsorted(row, edge, side='right') - 1
        if (not np.array_equal(col[edge], boundary.edge_pre) or
                not np.array_equal(post, boundary.edge_post) or
                not np.array_equal(counts[edge], boundary.edge_count)):
            raise ValueError('Boundary pair or contact count disagrees with CSR')

        # This private reference snapshot prevents later changes to caller-owned
        # graph and boundary arrays from changing the bound cutover semantics.
        self.boundary = copy.deepcopy(boundary)
        self.edge_weights = value[edge].copy()
        ordinary = value.copy()
        ordinary[edge] = 0.
        self.matrix = sparse.csr_matrix((ordinary, np.array(col, copy=True), np.array(row, copy=True)),
                                        shape=(n, n), copy=False)

    def route(self, activity, local_pre_activity):
        """Return non-APL graph sums and node-resolved APL membrane sums."""
        try:
            activity = np.asarray(activity, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid graph activity') from exc
        if activity.shape != (self.boundary.node_count,) or not np.isfinite(activity).all():
            raise ValueError('Invalid graph activity')
        graph, membrane = self.boundary.route(activity, local_pre_activity, self.edge_weights)
        graph = graph + self.matrix @ activity
        if not np.isfinite(graph).all():
            raise ValueError('Nonfinite routed graph output')
        return graph, membrane
