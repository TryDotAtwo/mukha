"""Adjoint contact interpolation and external-current scatter on a forest."""
import numpy as np

from apl_passive_forest import PassiveForest


class ProjectedContacts:
    """Rows remain rows; this is not a synaptic or neurotransmitter model."""

    def __init__(self, forest, child, fraction):
        if not isinstance(forest, PassiveForest):
            raise ValueError('Expected a validated passive forest')
        child = np.asarray(child)
        try:
            fraction = np.asarray(fraction, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid contact fraction') from exc
        if (child.ndim != 1 or child.dtype.kind not in 'iu' or fraction.shape != child.shape or
                np.any(child < 0) or np.any(child >= forest.n) or
                not np.all(np.isfinite(fraction)) or np.any(fraction < 0) or np.any(fraction > 1)):
            raise ValueError('Invalid projected contact')
        child = child.astype(np.int64, copy=True)
        parent = forest.parent[child]
        if np.any(parent < 0):
            raise ValueError('Contact child must have a parent segment')
        self.n, self.child, self.parent, self.fraction = forest.n, child, parent.copy(), fraction.copy()

    @staticmethod
    def _vector(value, size):
        try:
            array = np.asarray(value, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Invalid contact vector') from exc
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            raise ValueError('Invalid contact vector')
        return array

    def sample(self, voltage):
        voltage = self._vector(voltage, self.n)
        return ((1. - self.fraction) * voltage[self.parent] +
                self.fraction * voltage[self.child])

    def scatter(self, current):
        current = self._vector(current, len(self.child))
        return (np.bincount(self.parent, weights=(1. - self.fraction) * current, minlength=self.n) +
                np.bincount(self.child, weights=self.fraction * current, minlength=self.n))
