"""Reversible numerical routing between aggregate graph edges and APL contacts.

Weights and signals are abstract. This module does not define synaptic
physiology, model time, current units or how to modify a production CSR.
"""
import numpy as np

from apl_contact_bridge import ProjectedContacts
from apl_passive_forest import PassiveForest


def _integers(value, name):
    raw = np.asarray(value)
    if (raw.ndim != 1 or raw.dtype.kind not in 'iu' or
            (raw.dtype.kind == 'u' and len(raw) and np.any(raw > np.iinfo(np.int64).max))):
        raise ValueError('Invalid integer vector: ' + name)
    return raw.astype(np.int64, copy=True)


def _finite(value, size, name):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid numeric vector: ' + name) from exc
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError('Invalid numeric vector: ' + name)
    return result


def _pairs(pre, post):
    pairs = np.empty(len(pre), dtype=[('pre', '<i8'), ('post', '<i8')])
    pairs['pre'], pairs['post'] = pre, post
    return pairs


class Boundary:
    """Bind each unique contact row to exactly one aggregate boundary edge."""

    def __init__(self, *, node_count, forests, edge_id, edge_pre, edge_post, edge_count,
                 source_row, source_pre, source_post, projections):
        if (type(node_count) is not int or node_count <= 0 or not isinstance(forests, dict) or not forests or
                any(type(key) is not int or not 0 <= key < node_count or not isinstance(value, PassiveForest)
                    for key, value in forests.items())):
            raise ValueError('Invalid graph or forest identities')
        self.node_count = node_count
        self.forests = dict(forests)
        self.edge_id = _integers(edge_id, 'edge_id')
        self.edge_pre = _integers(edge_pre, 'edge_pre')
        self.edge_post = _integers(edge_post, 'edge_post')
        self.edge_count = _integers(edge_count, 'edge_count')
        self.source_row = _integers(source_row, 'source_row')
        self.source_pre = _integers(source_pre, 'source_pre')
        self.source_post = _integers(source_post, 'source_post')
        e, r = len(self.edge_id), len(self.source_row)
        if (not e or not r or any(len(a) != e for a in (self.edge_pre, self.edge_post, self.edge_count)) or
                any(len(a) != r for a in (self.source_pre, self.source_post)) or
                np.any(self.edge_id < 0) or np.any(self.source_row < 0) or
                len(np.unique(self.edge_id)) != e or len(np.unique(self.source_row)) != r or
                np.any(self.edge_count <= 0)):
            raise ValueError('Invalid boundary edges or rows')
        for value in (self.edge_pre, self.edge_post, self.source_pre, self.source_post):
            if np.any(value < 0) or np.any(value >= node_count):
                raise ValueError('Node identity outside graph')
        apl = list(self.forests)
        if not np.all(np.isin(self.edge_pre, apl) | np.isin(self.edge_post, apl)):
            raise ValueError('A boundary edge does not touch an APL')

        edge_pairs = _pairs(self.edge_pre, self.edge_post)
        order = np.argsort(edge_pairs, order=('pre', 'post'), kind='stable')
        sorted_pairs = edge_pairs[order]
        if e > 1 and np.any(sorted_pairs[1:] == sorted_pairs[:-1]):
            raise ValueError('Duplicate directed graph pair')
        row_pairs = _pairs(self.source_pre, self.source_post)
        positions = np.searchsorted(sorted_pairs, row_pairs)
        if np.any(positions >= e) or np.any(sorted_pairs[positions] != row_pairs):
            raise ValueError('Contact has no matching graph pair')
        self.row_edge = order[positions]
        if not np.array_equal(np.bincount(self.row_edge, minlength=e), self.edge_count):
            raise ValueError('Contact counts do not match graph')

        expected_keys = {(index, side) for index in apl for side in ('pre', 'post')}
        if not isinstance(projections, dict) or set(projections) != expected_keys:
            raise ValueError('Missing or extra contact projection group')
        self.group_rows, self.projected = {}, {}
        for index, side in expected_keys:
            group = projections[(index, side)]
            if not isinstance(group, dict) or set(group) != {'source_row', 'child', 'fraction'}:
                raise ValueError('Invalid projection fields')
            rows = _integers(group['source_row'], 'projection source_row')
            children = _integers(group['child'], 'projection child')
            fraction = _finite(group['fraction'], len(rows), 'projection fraction')
            selected = np.flatnonzero((self.source_pre if side == 'pre' else self.source_post) == index)
            if len(children) != len(rows) or len(rows) != len(selected) or len(np.unique(rows)) != len(rows):
                raise ValueError('Invalid projection row count')
            order = np.argsort(rows, kind='stable')
            if not np.array_equal(rows[order], np.sort(self.source_row[selected])):
                raise ValueError('Projection rows do not match source rows')
            positions = np.searchsorted(rows[order], self.source_row[selected])
            self.group_rows[(index, side)] = selected
            self.projected[(index, side)] = ProjectedContacts(self.forests[index],
                                                               children[order][positions], fraction[order][positions])

    def sample(self, voltage):
        """Interpolate per-contact source values; caller defines their meaning."""
        if not isinstance(voltage, dict) or set(voltage) != set(self.forests):
            raise ValueError('Missing or extra APL source values')
        return {index: self.projected[(index, 'pre')].sample(voltage[index]) for index in self.forests}

    def route(self, node_activity, local_pre_activity, edge_weight):
        """Return non-APL target sums and APL membrane sums in abstract units."""
        node_activity = _finite(node_activity, self.node_count, 'node activity')
        edge_weight = _finite(edge_weight, len(self.edge_id), 'edge weight')
        if not isinstance(local_pre_activity, dict) or set(local_pre_activity) != set(self.forests):
            raise ValueError('Missing or extra local source activities')
        signal = node_activity[self.source_pre].copy()
        for index in self.forests:
            selected = self.group_rows[(index, 'pre')]
            signal[selected] = _finite(local_pre_activity[index], len(selected), 'local source activity')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            try:
                contribution = (edge_weight[self.row_edge] / self.edge_count[self.row_edge]) * signal
            except FloatingPointError as exc:
                raise ValueError('Nonfinite contact contribution') from exc
        non_apl = ~np.isin(self.source_post, list(self.forests))
        graph = np.bincount(self.source_post[non_apl], weights=contribution[non_apl], minlength=self.node_count)
        membrane = {index: self.projected[(index, 'post')].scatter(contribution[self.group_rows[(index, 'post')]])
                    for index in self.forests}
        if not np.all(np.isfinite(graph)) or any(not np.all(np.isfinite(v)) for v in membrane.values()):
            raise ValueError('Nonfinite target sum')
        return graph, membrane
