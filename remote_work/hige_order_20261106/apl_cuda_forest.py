"""Fixed passive-forest CUDA slice; not a full neural or biological runtime."""
import ctypes
import hashlib
import json
import math
import threading

import numpy as np


I32P = ctypes.POINTER(ctypes.c_int32)
F64P = ctypes.POINTER(ctypes.c_double)
CHARP = ctypes.POINTER(ctypes.c_char)


def _vector(value, n, label):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid ' + label) from exc
    if array.shape != (n,) or not np.isfinite(array).all():
        raise ValueError('invalid ' + label)
    return np.ascontiguousarray(array)


def _prepare(parent, axial, cap, leak, rest, dt, capacity):
    if type(capacity) is not int or not 1 <= capacity <= 128:
        raise ValueError('invalid RHS capacity')
    raw = np.asarray(parent)
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or not 1 <= len(raw) <= 200000:
        raise ValueError('invalid parent vector')
    n = len(raw)
    if np.any(raw < -1) or np.any(raw >= n):
        raise ValueError('parent outside forest')
    parent = np.ascontiguousarray(raw, dtype=np.int32)
    if np.any(parent == np.arange(n)):
        raise ValueError('self edge')
    axial, cap = _vector(axial, n, 'axial conductance'), _vector(cap, n, 'capacitance')
    leak, rest = _vector(leak, n, 'leak'), _vector(rest, n, 'rest')
    try:
        dt = float(dt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid timestep') from exc
    if (not math.isfinite(dt) or dt <= 0. or np.any(axial < 0.) or np.any(cap <= 0.) or
            np.any(leak < 0.) or np.any(axial[parent == -1] != 0.)):
        raise ValueError('invalid passive parameters')
    children = [[] for _ in range(n)]
    order = []
    depth = np.zeros(n, dtype=np.int32)
    for node, par in enumerate(parent):
        if par < 0:
            order.append(node)
        else:
            children[int(par)].append(node)
    roots = len(order)
    for node in order:
        for child in children[node]:
            depth[child] = depth[node] + 1
            order.append(child)
    if len(order) != n:
        raise ValueError('parent relation is not a forest')
    max_depth = int(np.max(depth))
    if max_depth > 4096:
        raise ValueError('forest depth exceeds captured graph capacity')
    order = np.ascontiguousarray(order, dtype=np.int32)
    counts = np.bincount(depth, minlength=max_depth + 1)
    level_ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    if not np.array_equal(depth[order], np.repeat(np.arange(max_depth + 1), counts)):
        raise ValueError('invalid breadth-first level schedule')
    child_ptr = np.zeros(n + 1, dtype=np.int32)
    flat = []
    for i, group in enumerate(children):
        flat.extend(reversed(group))
        child_ptr[i + 1] = len(flat)
    child_ids = np.ascontiguousarray(flat, dtype=np.int32)
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            cdt = cap / dt
            diag = cdt + leak + axial
            mask = parent >= 0
            np.add.at(diag, parent[mask], axial[mask])
            for node in reversed(order):
                node = int(node)
                if not math.isfinite(diag[node]) or diag[node] <= 0.:
                    raise ValueError('singular elimination diagonal')
                par = int(parent[node])
                if par >= 0:
                    diag[par] -= axial[node] * axial[node] / diag[node]
    except FloatingPointError as exc:
        raise ValueError('invalid passive factorization') from exc
    if not np.isfinite(diag).all() or np.any(diag <= 0.) or not np.isfinite(cdt).all():
        raise ValueError('invalid passive factorization')
    data = {'parent': parent, 'child_ptr': child_ptr, 'child_ids': child_ids, 'level_nodes': order,
            'level_ptr': np.ascontiguousarray(level_ptr), 'axial': axial, 'diag': np.ascontiguousarray(diag),
            'cdt': np.ascontiguousarray(cdt), 'leak': leak, 'rest': rest}
    digest = hashlib.sha256(json.dumps({'dt_ms': dt, 'roots': roots, 'semantics': 'hines-fixed-v1'},
                                       sort_keys=True, allow_nan=False).encode())
    for name, array in data.items():
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode())
        digest.update(array.tobytes(order='C'))
    return data, digest.hexdigest(), roots


def _address(array, kind):
    return array.ctypes.data_as(kind)


class ForestCuda:
    """Own one GPU forest and run fixed-capacity, independent right-hand sides."""

    def __init__(self, parent, axial, cap, leak, rest, dt, *, capacity, library):
        self._lock = threading.Lock()
        self._handle = None
        data, self.config_sha256, self.root_count = _prepare(parent, axial, cap, leak, rest, dt, capacity)
        self.n, self.capacity = len(data['parent']), capacity
        self.max_depth = len(data['level_ptr']) - 2
        self._lib = ctypes.CDLL(str(library))
        self._lib.apl_forest_create.argtypes = [ctypes.c_int32] * 4 + [I32P] * 5 + [F64P] * 5 + [CHARP, ctypes.c_size_t]
        self._lib.apl_forest_create.restype = ctypes.c_void_p
        self._lib.apl_forest_run.argtypes = [ctypes.c_void_p, ctypes.c_int32, F64P, F64P, F64P, CHARP, ctypes.c_size_t]
        self._lib.apl_forest_run.restype = ctypes.c_int
        self._lib.apl_forest_destroy.argtypes = [ctypes.c_void_p]
        self._lib.apl_forest_destroy.restype = None
        error = ctypes.create_string_buffer(4096)
        ip = [_address(data[name], I32P) for name in ('parent', 'child_ptr', 'child_ids', 'level_nodes', 'level_ptr')]
        fp = [_address(data[name], F64P) for name in ('axial', 'diag', 'cdt', 'leak', 'rest')]
        self._handle = self._lib.apl_forest_create(self.n, len(data['child_ids']), self.max_depth + 1,
                                                    capacity, *ip, *fp, error, len(error))
        if not self._handle:
            raise RuntimeError('CUDA forest creation failed: ' + error.value.decode('utf8', errors='replace'))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.apl_forest_destroy(self._handle)
                self._handle = None

    def __del__(self):
        if getattr(self, '_handle', None):
            self.close()

    def run(self, old, current):
        try:
            old = np.asarray(old, dtype=np.float64)
            current = np.asarray(current, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('invalid RHS input') from exc
        if (old.ndim != 2 or old.shape[1] != self.n or not 1 <= old.shape[0] <= self.capacity or
                current.shape != old.shape or not np.isfinite(old).all() or not np.isfinite(current).all()):
            raise ValueError('invalid RHS shape, capacity or value')
        old, current = np.ascontiguousarray(old), np.ascontiguousarray(current)
        output = np.empty_like(old)
        error = ctypes.create_string_buffer(4096)
        with self._lock:
            if not self._handle:
                raise RuntimeError('forest is closed')
            rc = self._lib.apl_forest_run(self._handle, len(old), _address(old, F64P),
                                          _address(current, F64P), _address(output, F64P), error, len(error))
        if rc != 0:
            raise RuntimeError('CUDA forest failed: ' + error.value.decode('utf8', errors='replace'))
        if not np.isfinite(output).all():
            raise RuntimeError('nonfinite CUDA forest result')
        return output
