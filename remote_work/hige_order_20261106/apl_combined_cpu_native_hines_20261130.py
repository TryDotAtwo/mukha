"""Opt-in exact passive APL solve through the historical combined CPU tick."""
from copy import copy

import numpy as np

from apl_combined_cpu_reference_20261122 import CombinedCPUReference
from apl_hines_native_benchmark_20261130 import NativePassiveForest
from apl_passive_forest import PassiveForest


class _FixedCurrentForest(PassiveForest):
    def bind(self, library, capacity, leak, rest, dt):
        self._fixed = (capacity, leak, rest, dt)
        self._native = NativePassiveForest(library, self, capacity, leak, rest, dt)
        self._output = (np.empty(self.n), np.empty(self.n))

    def step(self, voltage_mv, capacitance_pf, leak_ns, leak_reversal_mv,
             injected_pa, synapse_ns, synapse_reversal_mv, dt_ms):
        capacity, leak, rest, dt = self._fixed
        if (capacitance_pf is not capacity or leak_ns is not leak or leak_reversal_mv != rest
                or dt_ms != dt or synapse_ns != 0.0 or synapse_reversal_mv != 0.0):
            raise ValueError('Native Hines requires the bound fixed-current passive configuration')
        first, second = self._output
        # The previous voltage remains intact until the enclosing tick commits.
        return self._native.step(voltage_mv, injected_pa, second if voltage_mv is first else first)


class NativeHinesCPUReference(CombinedCPUReference):
    """The same point, release and APL queues with a replaceable passive solver."""

    def __init__(self, row, col, counts, weight, boundary, *, apl_native_library, **kwargs):
        native_boundary = copy(boundary)
        native_boundary.forests = {key: _FixedCurrentForest(forest.parent, forest.axial)
                                   for key, forest in boundary.forests.items()}
        super().__init__(row, col, counts, weight, native_boundary, **kwargs)
        for key, forest in self.boundary.forests.items():
            forest.bind(apl_native_library, self.cap[key], self.leak[key], self.apl_rest[key], self.dt)
