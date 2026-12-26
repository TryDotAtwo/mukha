"""Timed APL reference with the native sensory refractory contract."""
import hashlib
import numpy as np

from apl_full_graph_timed import TimedFullGraphReference


class TimedFullGraphReferenceV2(TimedFullGraphReference):
    def __init__(self, cutover, *, sensory_mask, **params):
        super().__init__(cutover, **params)
        raw = np.asarray(sensory_mask)
        if (raw.shape != (self.boundary.node_count,) or raw.dtype.kind not in 'biu' or
                np.any((raw != 0) & (raw != 1)) or np.any(raw[list(self.apl)])):
            raise ValueError('Invalid sensory mask')
        self.sensory = raw.astype(bool, copy=True)
        self.config_digest = self._signature()

    def _signature(self):
        base = super()._signature()
        if not hasattr(self, 'sensory'):
            return base
        digest = hashlib.sha256(b'apl-timed-v2-sensory-mask\0' + bytes.fromhex(base))
        digest.update(memoryview(np.ascontiguousarray(self.sensory)).cast('B'))
        return digest.hexdigest()

    def step(self, point_drive_mv, apl_external_pa):
        output = super().step(point_drive_mv, apl_external_pa)
        self.ready_at[output['spikes'] & self.sensory] = self.tick - 1
        return output
