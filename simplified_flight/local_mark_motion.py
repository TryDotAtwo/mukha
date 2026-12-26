"""Causal motion input for an engineering LPT60 probe."""

import math

import numpy as np


def indexed_mark_error_pixels(rgb, *, rate=False):
    """Read signed image-row separation from the green zero mark."""
    image = np.asarray(rgb)
    if image.shape != (96, 192, 3) or not np.isfinite(image).all():
        raise ValueError("Unexpected right-eye exposure")
    first_column = 60 if rate else 71
    red, green, blue = image[34:63, first_column:104].transpose(2, 0, 1)
    mark = ((red < .2) & (green > .8) & (blue > .8) if rate else
            (red > .8) & (green < .2) & (blue < .2))
    zero = (green > .8) & (red < .2) & (blue < .2)
    if not mark.any() or not zero.any():
        return None
    return float(np.nonzero(zero)[0].mean() - np.nonzero(mark)[0].mean())


class LocalMarkMotion:
    """Detect vertical motion of a dark mark in a fixed window of one eye."""

    # Geometry is fixed for the front-oblique instrument in the right camera.
    # Estimate direction over 80 ms to reduce the effect of pixel quantization.
    EXPOSURE_MS = 20
    BASELINE_FRAMES = 4
    MAX_EQUILIBRIUM_MV = 10.935
    FULL_DRIVE_PIXELS = .8

    def __init__(self, center_column):
        self.center_column = center_column
        self.centroids = []

    def observe(self, rgb):
        image = np.asarray(rgb)
        if (image.shape != (96, 192, 3) or not np.isfinite(image).all()
                or not 8 <= self.center_column < 184):
            raise ValueError("Unexpected right-eye sample or mark window")
        window = image[34:63, self.center_column - 8:self.center_column + 9]
        darkness = np.maximum(.25 - window.mean(axis=2), 0.)
        weights = darkness.sum(axis=1)
        mass = weights.sum()
        row = None if mass == 0. else float(np.dot(weights, np.arange(34, 63)) / mass)
        self.centroids.append(row)
        if len(self.centroids) <= self.BASELINE_FRAMES:
            return 0., 0.
        prior = self.centroids[-1 - self.BASELINE_FRAMES]
        if row is None or prior is None:
            return 0., 0.
        delta = prior - row
        magnitude = self.MAX_EQUILIBRIUM_MV * min(1., abs(delta) / self.FULL_DRIVE_PIXELS)
        return (magnitude, 0.) if math.copysign(1., delta) > 0 else (0., magnitude)
