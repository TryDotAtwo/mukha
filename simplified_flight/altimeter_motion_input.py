"""Experimental pixel-to-motion-cell input for the physical throttle assay."""

from dataclasses import dataclass

import numpy as np

from .resident_pilot import ResidentPilot, compact_indices


def indexed_altimeter_mark_rows(right_rgb):
    """Return image rows for the needle and the low and high bezel references."""
    rgb = np.asarray(right_rgb)
    if rgb.shape != (96, 192, 3) or not np.isfinite(rgb).all():
        raise ValueError("unexpected altimeter exposure")
    marks = []
    for color in ((.92, .86, .66), (.14, .91, .30), (.69, .19, .91)):
        mask = np.all(np.abs(rgb - color) < .008, axis=-1)
        rows = np.flatnonzero(mask.any(axis=1))
        marks.append(float(rows.mean()) if rows.size else None)
    return tuple(marks)


def indexed_altimeter_drive(right_rgb):
    """Convert the visible needle position into a bounded low-height signal."""
    needle, low, high = indexed_altimeter_mark_rows(right_rgb)
    if needle is None or low is None or high is None or low - high < 3.:
        return 0.
    return float(np.clip(1. - 2. * (low - needle) / (low - high), 0., 1.))


@dataclass(frozen=True)
class AltimeterPilotSnapshot:
    pilot: object
    filter_state: object
    profile: tuple
    next_activity: tuple
    held_input: tuple


class AltimeterMotionInput:
    """Filter each exposure once and feed the previous exposure's mean activity."""

    exposure_ms = 20
    exposure_ticks = 200

    def __init__(self, detector, body_ids, motion_order, sources, *, increment_mv):
        pairs = sorted(zip(compact_indices(body_ids, sources), sources, strict=True))
        if not pairs or len(set(sources)) != len(pairs) or not np.isfinite(increment_mv) or increment_mv < 0.:
            raise ValueError("invalid optical input targets or scale")
        self.indices = np.array([index for index, _ in pairs], dtype=np.intp)
        self.columns = [motion_order.index(body) for _, body in pairs]
        self.detector = detector
        self.increment_mv = increment_mv
        self._previous = np.zeros(len(pairs))
        self._held = np.zeros(len(pairs))
        self.profile = (tuple(int(body) for _, body in pairs), tuple(self.columns), float(increment_mv))

    def project(self, eyes):
        expected_ms = self.detector.time_ms
        expected_tick = expected_ms * (self.exposure_ticks // self.exposure_ms)
        if expected_tick and eyes.tick == expected_tick - self.exposure_ticks:
            return self.indices, self._held
        if eyes.tick != expected_tick:
            raise ValueError("altimeter exposure clock differs from the visual filter")
        previous = self._previous
        self._previous = self._sample(expected_ms, eyes.right_rgb)
        self._held = previous * self.increment_mv
        return self.indices, self._held

    def _sample(self, expected_ms, right_rgb):
        current = np.zeros_like(self._previous)

        def collect(activity):
            current[:] += activity[self.columns]

        self.detector.advance(expected_ms, right_rgb, self.exposure_ms, observe_motion=collect)
        return current / self.exposure_ms


class IndexedAltimeterInput(AltimeterMotionInput):
    """Inject a bounded low-height cue identified from the right eye, at LPT60."""

    def __init__(self, detector, body_ids, motion_order, *, increment_mv):
        # The indexed path addresses LPT60, outside the motion-output population.
        super().__init__(detector, body_ids, (*motion_order, 10583), (10583,), increment_mv=increment_mv)
        self.profile = ("indexed_altimeter", self.profile)

    def _sample(self, expected_ms, right_rgb):
        activity = indexed_altimeter_drive(right_rgb)
        self.detector.advance(expected_ms, right_rgb, self.exposure_ms)
        return np.array([activity])


class ResidentAltimeterPilot(ResidentPilot):
    """Snapshot the detector alongside the resident circuit and muscle state."""

    def checkpoint(self):
        bridge = self.projector
        return AltimeterPilotSnapshot(super().checkpoint(), bridge.detector.checkpoint(), bridge.profile,
                                      tuple(bridge._previous), tuple(bridge._held))

    def restore(self, state):
        bridge = self.projector
        if (not isinstance(state, AltimeterPilotSnapshot) or state.profile != bridge.profile
                or state.filter_state.identity != bridge.detector.identity):
            raise ValueError("checkpoint has a different altimeter input profile")
        previous, held = (np.asarray(row, dtype=np.float64) for row in (state.next_activity, state.held_input))
        if any(row.shape != bridge.indices.shape or not np.all(np.isfinite(row) & (row >= 0.))
               for row in (previous, held)):
            raise ValueError("invalid altimeter input checkpoint")
        super().restore(state.pilot)
        bridge.detector.restore(state.filter_state)
        bridge._previous, bridge._held = previous, held
