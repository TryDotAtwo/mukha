"""Manifest-bound normal entry for checked, enabled APL execution.

The attestor and caller must establish provenance of the immutable manifest and
any noninitial resume token. This class validates their exact bytes and binding;
it does not claim biological correctness or authenticate an untrusted caller.
"""
import copy
import hashlib
import json
import re

import numpy as np
import torch

from apl_cuda_checked_owner_20261122 import CheckedOnOwner, FirstMismatchError, FIELDS

MAX_TICK = 1 << 23
RESERVE = 256 * 1024 * 1024
REFERENCE_FIELDS = tuple(x for x in FIELDS if x != 'arrived_point_source')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def manifest_digest(manifest):
    return hashlib.sha256(_canonical(manifest)).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def array_digest(value):
    value = np.ascontiguousarray(value)
    if value.dtype.hasobject:
        raise ValueError('Object array is not an attested field')
    result = hashlib.sha256(json.dumps([value.dtype.str, value.shape], allow_nan=False).encode())
    result.update(memoryview(value).cast('B'))
    return result.hexdigest()


def state_digest(state):
    result = hashlib.sha256(json.dumps({'tick': state['tick'], 'config_digest': state['config_digest']},
                                      sort_keys=True, allow_nan=False).encode())
    for name in ('point_voltage', 'point_synapse', 'ready_at', 'point_ring'):
        value = np.ascontiguousarray(state[name])
        if value.dtype.hasobject:
            raise ValueError('Invalid checkpoint array')
        result.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        result.update(memoryview(value).cast('B'))
    for name in ('apl_voltage', 'apl_synapse', 'local_ring'):
        for index in sorted(state[name]):
            value = np.ascontiguousarray(state[name][index])
            if value.dtype.hasobject:
                raise ValueError('Invalid checkpoint array')
            result.update(json.dumps([name, index, value.dtype.str, value.shape]).encode())
            result.update(memoryview(value).cast('B'))
    return result.hexdigest()


def window_for(manifest, state, length):
    return {'manifest_sha256': manifest_digest(manifest), 'mode': manifest['mode'],
            'graph_sha256': manifest['graph_sha256'], 'config_sha256': manifest['config_sha256'],
            'initial_state_sha256': state_digest(state), 'start_tick': state['tick'], 'length': length,
            'field_order': list(manifest['field_order'])}


def _check_descriptor(desc):
    if (type(desc) is not dict or set(desc) != {'dtype', 'shape', 'sha256'} or
            type(desc['dtype']) is not str or type(desc['shape']) is not list or
            len(desc['shape']) != 1 or type(desc['shape'][0]) is not int or desc['shape'][0] < 1 or
            not _hex(desc['sha256'])):
        raise ValueError('Invalid reference descriptor')


def _validate_manifest(manifest, digest, graph_sha256):
    if not _hex(digest) or not _hex(graph_sha256):
        raise ValueError('Invalid trusted digest')
    # Round-trip to detach from caller-owned nested mutable objects.
    raw = _canonical(manifest)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Reference manifest digest differs')
    plan = json.loads(raw)
    if (type(plan) is not dict or set(plan) != {'version', 'mode', 'graph_sha256', 'config_sha256',
            'initial_state_sha256', 'start_tick', 'length', 'field_order', 'ticks'} or
            type(plan['version']) is not int or plan['version'] != 1 or plan['mode'] != 'on' or
            plan['graph_sha256'] != graph_sha256 or not _hex(plan['config_sha256']) or
            not _hex(plan['initial_state_sha256']) or type(plan['start_tick']) is not int or
            type(plan['length']) is not int or not 1 <= plan['length'] <= 10000 or
            not 0 <= plan['start_tick'] < MAX_TICK or plan['start_tick'] + plan['length'] > MAX_TICK or
            plan['field_order'] != list(FIELDS) or type(plan['ticks']) is not list or
            len(plan['ticks']) != plan['length']):
        raise ValueError('Invalid reference manifest scope')
    for index, item in enumerate(plan['ticks']):
        if (type(item) is not dict or set(item) != {'tick', 'point_input', 'forest_input', 'fields'} or
                type(item['tick']) is not int or item['tick'] != plan['start_tick'] + index or
                type(item['fields']) is not dict or set(item['fields']) != set(FIELDS)):
            raise ValueError('Invalid manifest tick')
        for desc in (item['point_input'], item['forest_input'], *item['fields'].values()):
            _check_descriptor(desc)
    return plan


def _match(value, descriptor):
    return (value.dtype.str == descriptor['dtype'] and list(value.shape) == descriptor['shape'] and
            array_digest(value) == descriptor['sha256'])


class GuardedOnOwner(CheckedOnOwner):
    """Checked-only owner. The reference manifest is immutable for its lifetime."""

    def __init__(self, cutover, params, sensory_mask, *, graph_sha256, manifest, trusted_manifest_sha256,
                 resume_checkpoint=None, route_library, forest_library, timed_library, comparator_library):
        plan = _validate_manifest(manifest, trusted_manifest_sha256, graph_sha256)
        if resume_checkpoint is not None and (
                type(resume_checkpoint) is not dict or set(resume_checkpoint) != {'tick', 'state_sha256'} or
                type(resume_checkpoint['tick']) is not int or
                not plan['start_tick'] < resume_checkpoint['tick'] < plan['start_tick'] + plan['length'] or
                not _hex(resume_checkpoint['state_sha256'])):
            raise ValueError('Invalid separately attested resume checkpoint')
        self._plan = plan
        self._plan_sha256 = trusted_manifest_sha256
        self._resume = copy.deepcopy(resume_checkpoint)
        self._safe = None
        self._safe_sha256 = None
        self.last_window_preflight = None
        super().__init__(cutover, params, sensory_mask, route_library=route_library, forest_library=forest_library,
                         timed_library=timed_library, comparator_library=comparator_library)
        if self._reference.config_digest != plan['config_sha256']:
            self.close()
            raise ValueError('Owner configuration digest differs from attested reference')
        initial = {'mode': 'on', 'base': self._reference.checkpoint()}
        if (initial['base']['tick'] == plan['start_tick'] and
                state_digest(initial['base']) == plan['initial_state_sha256']):
            self._remember(initial)

    def _remember(self, state):
        self._safe = copy.deepcopy(state)
        self._safe_sha256 = state_digest(self._safe['base'])

    def checkpoint(self):
        if self._safe is None:
            raise RuntimeError('No attested initial or restored state')
        state = super().checkpoint()
        self._remember(state)
        return state

    def recoverable_checkpoint(self):
        if self._safe is None:
            raise RuntimeError('No prior confirmed checkpoint')
        return copy.deepcopy(self._safe)

    def restore(self, state):
        self._guard()
        if (type(state) is not dict or set(state) != {'mode', 'base'} or state['mode'] != 'on' or
                type(state['base']) is not dict or type(state['base'].get('tick')) is not int or
                state['base'].get('config_digest') != self._plan['config_sha256']):
            raise ValueError('Invalid checkpoint binding')
        tick = state['base']['tick']
        digest = state_digest(state['base'])
        initial = tick == self._plan['start_tick'] and digest == self._plan['initial_state_sha256']
        resumed = self._resume is not None and self._resume == {'tick': tick, 'state_sha256': digest}
        if not (initial or resumed):
            raise ValueError('Checkpoint is not attested for this trajectory')
        super().restore(state)
        self._remember(state)

    def advance(self, point_inputs, forest_inputs, expected=None, *, window=None):
        return self._guarded_advance(point_inputs, forest_inputs, expected, window)

    def advance_checked(self, point_inputs, forest_inputs, expected=None, *, window=None):
        return self._guarded_advance(point_inputs, forest_inputs, expected, window)

    def _guarded_advance(self, point_inputs, forest_inputs, expected, window):
        self._guard()
        if self._safe is None or self._safe['base']['tick'] != self.tick:
            raise ValueError('A confirmed boundary checkpoint is required')
        if (type(window) is not dict or set(window) != {'manifest_sha256', 'mode', 'graph_sha256',
                'config_sha256', 'initial_state_sha256', 'start_tick', 'length', 'field_order'} or
                window['manifest_sha256'] != self._plan_sha256 or window['mode'] != 'on' or
                window['graph_sha256'] != self._plan['graph_sha256'] or
                window['config_sha256'] != self._plan['config_sha256'] or
                window['initial_state_sha256'] != self._safe_sha256 or
                type(window['start_tick']) is not int or window['start_tick'] != self.tick or
                type(window['length']) is not int or not 1 <= window['length'] <= 10000 or
                window['field_order'] != list(FIELDS)):
            raise ValueError('Window metadata differs from the attested boundary')
        start, count = self.tick, window['length']
        if start < 0 or start >= MAX_TICK or start + count > MAX_TICK:
            raise ValueError('Window exceeds comparator tick range')
        offset = start - self._plan['start_tick']
        if offset < 0 or offset + count > self._plan['length']:
            raise ValueError('Window is outside attested reference')
        points, forests = np.asarray(point_inputs), np.asarray(forest_inputs)
        if (points.dtype != np.float64 or points.shape != (count, self.n) or
                forests.dtype != np.float64 or forests.shape != (count, self.f) or
                not np.isfinite(points).all() or not np.isfinite(forests).all() or
                np.any(points[:, list(self.apl)] != 0.)):
            raise ValueError('Invalid input schedule')
        if type(expected) is not dict or set(expected) != set(REFERENCE_FIELDS):
            raise ValueError('Invalid reference fields')
        arrays = {name: np.asarray(value) for name, value in expected.items()}
        for name, value in arrays.items():
            size = self.n if name in ('arrived_point', 'graph', 'spikes', 'point_voltage', 'point_synapse', 'ready_at') \
                else self.l if name in ('arrived_local', 'emitted_local') else self.f
            dtype = np.uint8 if name == 'spikes' else np.int64 if name == 'ready_at' else np.float64
            if (value.shape != (count, size) or value.dtype != dtype or
                    (value.dtype.kind == 'f' and not np.isfinite(value).all())):
                raise ValueError('Invalid reference ' + name)
        if (np.any((arrays['arrived_point'] != 0.) & (arrays['arrived_point'] != 1.)) or
                np.any((arrays['spikes'] != 0) & (arrays['spikes'] != 1))):
            raise ValueError('Expected binary events')
        per_tick = 50 * self.n + 40 * self.f + 16 * self.l
        free, total = torch.cuda.mem_get_info()
        capacity = min(10000, max(0, (int(free) - RESERVE) // per_tick))
        if count > capacity:
            raise MemoryError('Reference window exceeds current free VRAM after reserve')
        self.last_window_preflight = {'free_bytes': int(free), 'total_bytes': int(total),
                                      'bytes_per_tick': per_tick, 'reserve_bytes': RESERVE,
                                      'max_ticks': int(capacity), 'requested_ticks': count}
        for k in range(count):
            row = self._plan['ticks'][offset + k]
            if not _match(points[k], row['point_input']) or not _match(forests[k], row['forest_input']):
                raise ValueError('Input differs from attested reference at tick ' + str(start + k))
            for name in FIELDS:
                value = arrays['arrived_point'][k].astype(np.uint8) if name == 'arrived_point_source' else arrays[name][k]
                if not _match(value, row['fields'][name]):
                    raise ValueError('Field differs from attested reference: ' + name + ' tick ' + str(start + k))
        try:
            return super().advance_checked(points, forests, arrays)
        except FirstMismatchError as exc:
            field = exc.details['field']
            exc.details['phase'] = ('prepare' if field in ('arrived_point_source', 'arrived_point', 'arrived_local',
                                                             'emitted_local', 'forest_input') else
                                    'forest' if field == 'membrane' else 'route' if field == 'graph' else 'finish')
            raise
