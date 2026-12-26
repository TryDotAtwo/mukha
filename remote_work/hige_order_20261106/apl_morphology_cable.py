"""Hypothesis-labeled passive frustum cable; this is not a calibrated neuron."""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from apl_passive_forest import PassiveForest


def geometry(parent, xyz, radius, source_unit_m, ra_ohm_m, rm_ohm_m2, cm_f_m2):
    """Mass-lump tapered edge lateral areas, with exact axial frustum resistance.

    Coordinate/radius units and physical parameters are hypotheses supplied by
    the caller. End caps and soma membrane are not included.
    """
    raw = np.asarray(parent)
    topology = PassiveForest(raw, np.where(raw == -1, 0., 1.))
    parent = topology.parent
    points = np.asarray(xyz, dtype=np.float64)
    radii = np.asarray(radius, dtype=np.float64)
    parameters = (source_unit_m, ra_ohm_m, rm_ohm_m2, cm_f_m2)
    try:
        scale, ra, rm, cm = (float(x) for x in parameters)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid physical parameters') from exc
    if (not all(math.isfinite(x) and x > 0. for x in (scale, ra, rm, cm)) or
            points.shape != (topology.n, 3) or radii.shape != (topology.n,) or
            not np.all(np.isfinite(points)) or not np.all(np.isfinite(radii)) or
            np.any(radii <= 0.)):
        raise ValueError('Invalid physical geometry or parameters')
    edges = np.flatnonzero(parent >= 0)
    length = np.linalg.norm(points[edges] - points[parent[edges]], axis=1) * scale
    if not np.all(np.isfinite(length)) or np.any(length <= 0.):
        raise ValueError('Edges must have finite positive length')
    r0, r1 = radii[parent[edges]] * scale, radii[edges] * scale
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            area = math.pi * (r0 + r1) * np.hypot(length, r1 - r0)
            axial_edge_ns = math.pi * r0 * r1 / (ra * length) * 1e9
            lumped = np.zeros(topology.n, dtype=np.float64)
            np.add.at(lumped, parent[edges], area / 2.)
            np.add.at(lumped, edges, area / 2.)
            axial = np.zeros(topology.n, dtype=np.float64)
            axial[edges] = axial_edge_ns
            cap = lumped * cm * 1e12
            leak = lumped / rm * 1e9
        except FloatingPointError as exc:
            raise ValueError('Physical geometry overflow') from exc
    if (np.any(cap <= 0.) or not all(np.all(np.isfinite(x)) for x in (lumped, axial, cap, leak))):
        raise ValueError('A component has no finite membrane surface')
    return {'area_m2': lumped, 'axial_ns': axial, 'cap_pf': cap, 'leak_ns': leak}


class SparseStepper:
    """Backward-Euler passive step using a fixed sparse matrix and LU solve."""

    def __init__(self, parent, axial_ns, cap_pf, leak_ns, dt_ms):
        topology = PassiveForest(parent, axial_ns)
        self.n = topology.n
        self.parent = topology.parent
        self.axial = topology.axial
        self.cap = self._vector(cap_pf, 'capacitance')
        leak = self._vector(leak_ns, 'leak')
        try:
            dt = float(dt_ms)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid step duration') from exc
        if not math.isfinite(dt) or dt <= 0. or np.any(self.cap <= 0.) or np.any(leak < 0.):
            raise ValueError('Invalid passive parameters')
        self.mass = self.cap / dt
        edges = np.flatnonzero(self.parent >= 0)
        diagonal = self.mass + leak + self.axial
        np.add.at(diagonal, self.parent[edges], self.axial[edges])
        ids = np.arange(self.n)
        rows = np.concatenate((ids, edges, self.parent[edges]))
        cols = np.concatenate((ids, self.parent[edges], edges))
        data = np.concatenate((diagonal, -self.axial[edges], -self.axial[edges]))
        matrix = coo_matrix((data, (rows, cols)), shape=(self.n, self.n)).tocsc()
        self.factor = splu(matrix, permc_spec='MMD_AT_PLUS_A')

    def _vector(self, value, name):
        try:
            result = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid ' + name) from exc
        if result.shape != (self.n,) or not np.all(np.isfinite(result)):
            raise ValueError('Invalid ' + name)
        return result

    def step(self, voltage_mv, injected_pa):
        voltage = self._vector(voltage_mv, 'voltage')
        current = self._vector(injected_pa, 'current')
        result = self.factor.solve(self.mass * voltage + current)
        if not np.all(np.isfinite(result)):
            raise ValueError('Nonfinite cable response')
        return result


def select_candidate(predictions, training_curves, train_samples):
    """Select using only the equal-fly training mean and a fixed time prefix."""
    candidates = np.asarray(predictions, dtype=np.float64)
    training = np.asarray(training_curves, dtype=np.float64)
    if (candidates.ndim != 2 or training.ndim != 2 or not len(candidates) or not len(training) or
            candidates.shape[1] != training.shape[1] or not isinstance(train_samples, (int, np.integer)) or
            train_samples <= 0 or train_samples > candidates.shape[1] or
            not np.all(np.isfinite(candidates)) or not np.all(np.isfinite(training))):
        raise ValueError('Invalid training curves or candidates')
    mean = np.mean(training[:, :train_samples], axis=0)
    errors = np.sqrt(np.mean((candidates[:, :train_samples] - mean) ** 2, axis=1))
    return int(np.argmin(errors)), errors
