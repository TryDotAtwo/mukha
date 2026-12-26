"""Implicit passive compartment step on a forest; no biological calibration."""
import math

import numpy as np


class PassiveForest:
    """O(N) Hines elimination for a fixed forest and fixed axial conductances.

    Units are mV, pF, nS, pA and ms. A root has parent -1 and axial conductance
    zero. Each nonroot edge conductance is symmetric between its two ends.
    Synaptic conductances are held fixed over the step. No active channels,
    plasticity, delay, morphology conversion, or full-brain coupling is implied.
    """

    def __init__(self, parent, axial_ns):
        raw = np.asarray(parent)
        if raw.ndim != 1 or not len(raw) or raw.dtype.kind not in 'iu':
            raise ValueError('Parent must be a nonempty integer vector')
        n = len(raw)
        if np.any(raw < -1) or np.any(raw >= n):
            raise ValueError('Parent index outside forest')
        self.parent = raw.astype(np.int64)
        if np.any(self.parent == np.arange(n)):
            raise ValueError('Self edge')
        try:
            self.axial = np.asarray(axial_ns, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid axial conductance') from exc
        if (self.axial.shape != (n,) or not np.all(np.isfinite(self.axial)) or
                np.any(self.axial < 0.) or np.any(self.axial[self.parent == -1] != 0.)):
            raise ValueError('Invalid axial conductance')
        self.axial = self.axial.copy()
        children = [[] for _ in range(n)]
        order = []
        for node, parent_node in enumerate(self.parent):
            if parent_node < 0:
                order.append(node)
            else:
                children[int(parent_node)].append(node)
        for node in order:
            order.extend(children[node])
        if len(order) != n:
            raise ValueError('Parent relation is not a forest')
        self.order = order
        self.n = n

    def _vector(self, value, name):
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid ' + name) from exc
        if array.ndim == 0:
            array = np.full(self.n, array, dtype=np.float64)
        if array.shape != (self.n,) or not np.all(np.isfinite(array)):
            raise ValueError('Invalid ' + name)
        return array

    def step(self, voltage_mv, capacitance_pf, leak_ns, leak_reversal_mv,
             injected_pa, synapse_ns, synapse_reversal_mv, dt_ms):
        try:
            dt = float(dt_ms)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid step duration') from exc
        if not math.isfinite(dt) or dt <= 0.:
            raise ValueError('Invalid step duration')
        v = self._vector(voltage_mv, 'voltage')
        c = self._vector(capacitance_pf, 'capacitance')
        leak = self._vector(leak_ns, 'leak conductance')
        e_leak = self._vector(leak_reversal_mv, 'leak reversal')
        current = self._vector(injected_pa, 'injected current')
        synapse = self._vector(synapse_ns, 'synapse conductance')
        e_syn = self._vector(synapse_reversal_mv, 'synapse reversal')
        if np.any(c <= 0.) or np.any(leak < 0.) or np.any(synapse < 0.):
            raise ValueError('Capacitance and conductances violate passivity')
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                diag = c / dt + leak + synapse + self.axial
                mask = self.parent >= 0
                np.add.at(diag, self.parent[mask], self.axial[mask])
                rhs = c / dt * v + leak * e_leak + synapse * e_syn + current
                for node in reversed(self.order):
                    if diag[node] <= 0. or not math.isfinite(diag[node]):
                        raise ValueError('Elimination is numerically singular')
                    parent_node = self.parent[node]
                    if parent_node >= 0:
                        g = self.axial[node]
                        diag[parent_node] -= g * g / diag[node]
                        rhs[parent_node] += g * rhs[node] / diag[node]
                out = np.empty(self.n, dtype=np.float64)
                for node in self.order:
                    parent_node = self.parent[node]
                    drive = rhs[node] if parent_node < 0 else rhs[node] + self.axial[node] * out[parent_node]
                    out[node] = drive / diag[node]
        except FloatingPointError as exc:
            raise ValueError('Numerical overflow in passive step') from exc
        if not np.all(np.isfinite(out)):
            raise ValueError('Nonfinite passive step')
        return out
