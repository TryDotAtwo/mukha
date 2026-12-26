"""Immutable deterministic CUDA contact router; no graph or time integration."""
import ctypes
import hashlib
import json
import threading

import numpy as np

from apl_graph_routing import Boundary


I32P = ctypes.POINTER(ctypes.c_int32)
F64P = ctypes.POINTER(ctypes.c_double)
CHARP = ctypes.POINTER(ctypes.c_char)


def _intvec(value, size, label):
    x = np.asarray(value)
    if x.ndim != 1 or x.shape != (size,) or x.dtype.kind not in 'iu':
        raise ValueError('invalid integer vector: ' + label)
    if x.dtype.kind == 'u' and np.any(x > np.iinfo(np.int64).max):
        raise ValueError('integer overflow: ' + label)
    return x.astype(np.int64, copy=True)


def _realvec(value, size, label):
    try:
        x = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid numeric vector: ' + label) from exc
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError('invalid numeric vector: ' + label)
    return np.ascontiguousarray(x)


def _group(destination, rows, bins):
    if len(destination) != len(rows) or np.any(destination < 0) or np.any(destination >= bins):
        raise ValueError('invalid grouped destination')
    order = np.argsort(destination, kind='stable')
    count = np.bincount(destination, minlength=bins)
    offsets = np.empty(bins + 1, dtype=np.int32)
    offsets[0] = 0
    offsets[1:] = np.cumsum(count, dtype=np.int64)
    return np.ascontiguousarray(offsets), np.ascontiguousarray(rows[order], dtype=np.int32)


def _prepare(b, edge_weight):
    if not isinstance(b, Boundary) or type(b.node_count) is not int or not 1 <= b.node_count <= 200000:
        raise ValueError('invalid contact boundary')
    n = b.node_count
    if type(b.forests) is not dict or len(b.forests) != 2 or any(type(i) is not int or not 0 <= i < n for i in b.forests):
        raise ValueError('expected two distinct APL forests')
    apl = tuple(sorted(b.forests))
    e, c = len(b.edge_id), len(b.source_row)
    if not 1 <= e <= 1000000 or not 1 <= c <= 1000000:
        raise ValueError('contact capacity exceeded')
    edge_id = _intvec(b.edge_id, e, 'edge id')
    edge_pre = _intvec(b.edge_pre, e, 'edge pre')
    edge_post = _intvec(b.edge_post, e, 'edge post')
    edge_count = _intvec(b.edge_count, e, 'edge count')
    row_id = _intvec(b.source_row, c, 'row id')
    source_pre = _intvec(b.source_pre, c, 'source pre')
    source_post = _intvec(b.source_post, c, 'source post')
    row_edge = _intvec(b.row_edge, c, 'row edge')
    weight = _realvec(edge_weight, e, 'edge weight')
    if (np.any(edge_id < 0) or len(np.unique(edge_id)) != e or np.any(row_id < 0) or
        len(np.unique(row_id)) != c or np.any(edge_count <= 0) or
        any(np.any((a < 0) | (a >= n)) for a in (edge_pre, edge_post, source_pre, source_post)) or
        np.any((row_edge < 0) | (row_edge >= e))):
        raise ValueError('invalid IDs, counts or endpoints')
    pairs = np.column_stack((edge_pre, edge_post))
    if (len(np.unique(pairs, axis=0)) != e or not np.all(np.isin(edge_pre, apl) | np.isin(edge_post, apl)) or
        not np.array_equal(source_pre, edge_pre[row_edge]) or not np.array_equal(source_post, edge_post[row_edge]) or
        not np.array_equal(np.bincount(row_edge, minlength=e), edge_count)):
        raise ValueError('contact-edge ownership mismatch')
    expected_groups = {(i, side) for i in apl for side in ('pre', 'post')}
    if set(b.group_rows) != expected_groups or set(b.projected) != expected_groups:
        raise ValueError('missing or extra projection group')
    offsets, local_sizes = {}, {}
    f, l = 0, 0
    for i in apl:
        forest = b.forests[i]
        if (type(forest.n) is not int or forest.n <= 0 or f + forest.n > 200000 or
                np.asarray(forest.parent).shape != (forest.n,)):
            raise ValueError('invalid forest dimension')
        offsets[i] = f
        f += forest.n
        local_sizes[i] = int(np.count_nonzero(source_pre == i))
        l += local_sizes[i]
    if l > 1000000:
        raise ValueError('local signal capacity exceeded')
    src = source_pre.astype(np.int32)
    fraction = np.zeros(c, dtype=np.float64)
    parent_dst = np.full(c, -1, dtype=np.int64)
    child_dst = np.full(c, -1, dtype=np.int64)
    local_offset = 0
    for i in apl:
        for side in ('pre', 'post'):
            selected = np.flatnonzero((source_pre if side == 'pre' else source_post) == i)
            group = _intvec(b.group_rows[(i, side)], len(selected), 'group rows')
            if not np.array_equal(group, selected):
                raise ValueError('group does not own exactly its rows')
            proj = b.projected[(i, side)]
            child = _intvec(proj.child, len(selected), 'projection child')
            par = _intvec(proj.parent, len(selected), 'projection parent')
            fr = _realvec(proj.fraction, len(selected), 'projection fraction')
            forest = b.forests[i]
            if (np.any((child < 0) | (child >= forest.n)) or np.any((par < 0) | (par >= forest.n)) or
                np.any((fr < 0.) | (fr > 1.)) or not np.array_equal(par, np.asarray(forest.parent)[child])):
                raise ValueError('invalid projection')
            if side == 'pre':
                src[selected] = -(local_offset + np.arange(len(selected), dtype=np.int32) + 1)
                local_offset += len(selected)
            else:
                parent_dst[selected] = offsets[i] + par
                child_dst[selected] = offsets[i] + child
                fraction[selected] = fr
    if local_offset != l:
        raise ValueError('local source ownership mismatch')
    post_apl = np.isin(source_post, apl)
    ordinary_rows, forest_rows = np.flatnonzero(~post_apl), np.flatnonzero(post_apl)
    if (np.any(parent_dst[ordinary_rows] != -1) or np.any(child_dst[ordinary_rows] != -1) or
        np.any(parent_dst[forest_rows] < 0) or np.any(child_dst[forest_rows] < 0)):
        raise ValueError('target ownership mismatch')
    graph_ptr, graph_rows = _group(source_post[ordinary_rows], ordinary_rows, n)
    parent_ptr, parent_rows = _group(parent_dst[forest_rows], forest_rows, f)
    child_ptr, child_rows = _group(child_dst[forest_rows], forest_rows, f)
    per_contact = np.ascontiguousarray(weight[row_edge] / edge_count[row_edge], dtype=np.float64)
    if not np.isfinite(per_contact).all():
        raise ValueError('invalid contact weights')
    arrays = {'source': np.ascontiguousarray(src), 'graph_ptr': graph_ptr, 'graph_rows': graph_rows,
              'parent_ptr': parent_ptr, 'parent_rows': parent_rows, 'child_ptr': child_ptr,
              'child_rows': child_rows, 'weight': per_contact, 'fraction': fraction}
    digest = hashlib.sha256(json.dumps({'n': n, 'f': f, 'c': c, 'l': l, 'apl': apl,
        'semantics': 'contact-ownership-fixed-order-v1'}, sort_keys=True, allow_nan=False).encode())
    for name, arr in arrays.items():
        digest.update(json.dumps([name, arr.dtype.str, arr.shape]).encode())
        digest.update(arr.tobytes(order='C'))
    return arrays, digest.hexdigest(), apl, offsets, local_sizes, (n, f, c, l, len(ordinary_rows), len(forest_rows))


def _ptr(array, kind):
    return array.ctypes.data_as(kind)


class RouterCuda:
    """Own a fixed boundary and perform isolated per-contact routing on one GPU."""

    def __init__(self, boundary, edge_weight, *, library):
        self._lock, self._handle = threading.Lock(), None
        arrays, self.config_sha256, self.apl, self.offsets, self.local_sizes, dims = _prepare(boundary, edge_weight)
        self.n, self.f, self.c, self.l, ordinary, forest = dims
        self.forest_sizes = {i: boundary.forests[i].n for i in self.apl}
        self._lib = ctypes.CDLL(str(library))
        self._lib.apl_route_create.argtypes = [ctypes.c_int32]*6 + [I32P]*7 + [F64P]*2 + [CHARP, ctypes.c_size_t]
        self._lib.apl_route_create.restype = ctypes.c_void_p
        self._lib.apl_route_run.argtypes = [ctypes.c_void_p, F64P, F64P, F64P, F64P, CHARP, ctypes.c_size_t]
        self._lib.apl_route_run.restype = ctypes.c_int
        self._lib.apl_route_destroy.argtypes = [ctypes.c_void_p]
        self._lib.apl_route_destroy.restype = None
        ip = [_ptr(arrays[k], I32P) for k in ('source', 'graph_ptr', 'graph_rows', 'parent_ptr', 'parent_rows', 'child_ptr', 'child_rows')]
        fp = [_ptr(arrays[k], F64P) for k in ('weight', 'fraction')]
        error = ctypes.create_string_buffer(4096)
        self._handle = self._lib.apl_route_create(*dims, *ip, *fp, error, len(error))
        if not self._handle:
            raise RuntimeError('CUDA route creation failed: ' + error.value.decode('utf8', errors='replace'))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.apl_route_destroy(self._handle)
                self._handle = None

    def __del__(self):
        if getattr(self, '_handle', None):
            self.close()

    def route(self, point, local):
        point = _realvec(point, self.n, 'point activity')
        if type(local) is not dict or set(local) != set(self.apl):
            raise ValueError('missing or extra local activity')
        parts = [_realvec(local[i], self.local_sizes[i], 'local activity') for i in self.apl]
        local_vector = np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)
        graph, membrane = np.empty(self.n, dtype=np.float64), np.empty(self.f, dtype=np.float64)
        error = ctypes.create_string_buffer(4096)
        with self._lock:
            if not self._handle:
                raise RuntimeError('router is closed')
            rc = self._lib.apl_route_run(self._handle, _ptr(point, F64P), _ptr(local_vector, F64P),
                                          _ptr(graph, F64P), _ptr(membrane, F64P), error, len(error))
        if rc != 0:
            raise RuntimeError('CUDA route failed: ' + error.value.decode('utf8', errors='replace'))
        if not np.isfinite(graph).all() or not np.isfinite(membrane).all():
            raise RuntimeError('nonfinite CUDA route')
        return graph, {i: membrane[self.offsets[i]:self.offsets[i]+self.forest_sizes[i]].copy() for i in self.apl}
