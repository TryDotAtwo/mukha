"""Bounded voltage-based readout for a single sweep through the Gür luminances.

The engineering calcium null is a rectified voltage deviation passed through
one shared causal low-pass filter. The 200 ms time constant rounds the scale of
the GCaMP6f single-AP half decay described by Chen et al. (doi:10.1038/nature12354)
in mouse cortex. It is fixed before model output and does not calibrate any fly
terminal. Unity DC gain preserves voltage-derived mV units.
"""

import math
import operator

import numpy as np


FAMILIES = ("L2", "L3", "Tm4", "Tm9")
N_LEVELS = 5
EPOCH_MS = 4000.0
FREQUENCY_HZ = 1.0
CALCIUM_PROXY_TAU_MS = 200.0
F1_FLOOR_MV = 1e-8
EXPERIMENT_DOI = "10.1038/s41467-024-52724-5"


def _contrast(slopes):
    off = slopes["Tm9"] - slopes["L3"]
    other = slopes["Tm4"] - slopes["L2"]
    return {"Tm9_minus_L3": off, "Tm4_minus_L2": other, "difference_of_differences": off - other}


def _body_groups(body_ids, groups):
    indices = {int(body): index for index, body in enumerate(body_ids)}
    used = set()
    mapped = {}
    for label, column in groups.items():
        key = str(label)
        if key in mapped or set(column) - set(FAMILIES):
            raise ValueError(f"invalid or repeated column {label}")
        members = {}
        for family in FAMILIES:
            ids = [operator.index(body) for body in column.get(family, ())]
            if set(ids) - indices.keys() or set(ids) & used or len(ids) != len(set(ids)):
                raise ValueError(f"unknown or repeated body in {label}, {family}")
            used.update(ids)
            members[family] = np.array([indices[body] for body in ids], dtype=np.intp)
        mapped[key] = members
    if not mapped:
        raise ValueError("at least one anatomical column is required")
    return mapped


class LuminanceReadout:
    """Consume equally spaced point voltages and retain O(levels × cells) statistics.

    Order the input columns exactly as `body_ids`. `groups` maps column IDs to
    families containing their body IDs. The reference vector comes from one
    initial checkpoint and stays constant throughout. Optional prehistory starts
    at equilibrium at that reference and advances the same filter. `first_tick`
    is the absolute trace tick of the first incoming sample in each chunk.
    """

    def __init__(self, body_ids, groups, photons, reference_mv, *, dt_ms=0.1,
                 sample_stride_ticks=100, level_order=tuple(range(N_LEVELS)),
                 phase_order=("mean", "drift")):
        self.body_ids = np.asarray(body_ids)
        if (self.body_ids.ndim != 1 or self.body_ids.size == 0 or self.body_ids.dtype.kind not in "iu"
                or len(np.unique(self.body_ids)) != len(self.body_ids)):
            raise ValueError("trace body IDs must be a unique nonempty integer vector")
        self.body_ids = self.body_ids.copy()
        self.body_ids.flags.writeable = False
        self._groups = _body_groups(self.body_ids, groups)
        self._photons = np.array(photons, dtype=np.float64)
        if (self._photons.shape != (N_LEVELS,) or not np.isfinite(self._photons).all()
                or np.any(self._photons <= 0) or np.any(np.diff(self._photons) <= 0)):
            raise ValueError("the five photon levels must be finite, positive and increasing")
        self._reference = np.array(reference_mv, dtype=np.float64)
        if self._reference.shape != self.body_ids.shape or not np.isfinite(self._reference).all():
            raise ValueError("the finite reference voltage vector must match the trace bodies")

        self._stride = operator.index(sample_stride_ticks)
        self._sample_ms = float(dt_ms) * self._stride
        if self._stride < 1 or not math.isfinite(self._sample_ms) or not 0 < self._sample_ms <= 100:
            raise ValueError("voltage cadence must be fixed, positive and at least 10 Hz")
        self._samples_per_epoch = round(EPOCH_MS / self._sample_ms)
        if not math.isclose(self._samples_per_epoch * self._sample_ms, EPOCH_MS, rel_tol=0, abs_tol=1e-9):
            raise ValueError("sample cadence must divide the four-second epoch exactly")

        levels = tuple(map(operator.index, level_order))
        phases = tuple(phase_order)
        if sorted(levels) != list(range(N_LEVELS)) or sorted(phases) != ["drift", "mean"]:
            raise ValueError("exactly one presentation per level and one window per phase are supported")
        self._schedule = [(level, phase) for level in levels for phase in phases]
        self._window = 0
        self._seen = 0
        self._first_tick = None
        self._next_tick = None
        self._prehistory_samples = 0

        count = self._samples_per_epoch
        time_s = np.arange(count) * (self._sample_ms / 1000)
        kernel = np.blackman(count) * np.exp(-2j * math.pi * FREQUENCY_HZ * time_s)
        self._kernel = (2.0 / count) * (kernel - kernel.mean())
        self._observer_step = -math.expm1(-self._sample_ms / CALCIUM_PROXY_TAU_MS)
        self._proxy = np.zeros(len(self.body_ids))
        self._f1_sum = np.zeros((2, len(self.body_ids)), dtype=np.complex128)
        self._f1 = {phase: np.empty((2, N_LEVELS, len(self.body_ids))) for phase in phases}

    def _samples(self, voltage_samples, tick):
        samples = np.asarray(voltage_samples, dtype=np.float64)
        if samples.ndim == 1:
            samples = samples[None, :]
        if (samples.ndim != 2 or samples.shape[1] != len(self.body_ids) or not len(samples)
                or not np.isfinite(samples).all()):
            raise ValueError("voltage sample chunk has invalid shape or nonfinite values")
        first = operator.index(tick)
        if first < 0 or (self._next_tick is not None and first != self._next_tick):
            raise ValueError(f"voltage cadence gap or duplicate at tick {first}; expected {self._next_tick}")
        return samples, first

    def _advance_proxy(self, delta):
        self._proxy += self._observer_step * (np.maximum(delta, 0.0) - self._proxy)

    def _commit_cadence(self, first, count):
        if self._first_tick is None:
            self._first_tick = first
        self._next_tick = first + self._stride * count

    def consume_prehistory(self, voltage_samples, *, first_tick):
        if self._window or self._seen:
            raise ValueError("prehistory must precede the first stimulus window")
        samples, first = self._samples(voltage_samples, first_tick)
        for sample in samples:
            self._advance_proxy(sample - self._reference)
        self._commit_cadence(first, len(samples))
        self._prehistory_samples += len(samples)

    def consume(self, level_index, phase, voltage_samples, *, first_tick):
        if (self._window >= len(self._schedule)
                or (operator.index(level_index), phase) != self._schedule[self._window]):
            raise ValueError(f"unexpected luminance window {(level_index, phase)}")
        samples, first = self._samples(voltage_samples, first_tick)
        stop = self._seen + len(samples)
        if stop > self._samples_per_epoch:
            raise ValueError("voltage chunk crosses the end of the four-second window")
        for sample, weight in zip(samples, self._kernel[self._seen:stop], strict=True):
            delta = sample - self._reference
            self._advance_proxy(delta)
            self._f1_sum[0] += self._proxy * weight
            self._f1_sum[1] += delta * weight
        self._commit_cadence(first, len(samples))
        self._seen = stop
        if stop == self._samples_per_epoch:
            self._f1[phase][:, level_index] = np.abs(self._f1_sum)
            self._f1_sum.fill(0)
            self._seen = 0
            self._window += 1

    def _observer(self, observer_index, weights):
        drift = self._f1["drift"][observer_index]
        uniform = self._f1["mean"][observer_index]
        maximum = drift.max(axis=0)
        valid = maximum > F1_FLOOR_MV
        normalized = np.divide(drift, maximum, where=valid, out=np.zeros_like(drift))
        slopes = weights @ normalized
        columns = {label: {family: indices[valid[indices]] for family, indices in column.items()}
                   for label, column in self._groups.items()}
        matched = [label for label, column in columns.items() if all(len(ids) for ids in column.values())]
        by_type = {}
        for family in FAMILIES:
            members = [columns[label][family] for label in matched]
            count = int(sum(len(indices) for indices in members))
            anatomical = [column[family] for column in self._groups.values()]
            by_type[family] = {
                "anatomical_bodies": int(sum(len(ids) for ids in anatomical)),
                "valid_bodies": int(sum(np.sum(valid[ids]) for ids in anatomical)),
                "matched_bodies": count,
                "equal_column_f1_shape": np.mean(
                    [normalized[:, ids].mean(axis=1) for ids in members], axis=0).tolist() if members else None,
                "equal_column_mean_slope": float(np.mean(
                    [slopes[ids].mean() for ids in members])) if members else None,
            }
        return {
            "matched_column_count": len(matched),
            "matched_columns": matched,
            "by_family": by_type,
            "contrast": _contrast({family: by_type[family]["equal_column_mean_slope"] for family in FAMILIES})
            if matched else None,
            "above_uniform_f1_bodies": int(np.sum(valid & (maximum > uniform.max(axis=0)))),
            "body_drift_f1_mv": drift.T.tolist(),
            "body_uniform_f1_mv": uniform.T.tolist(),
            "body_slopes": [float(slope) if used else None for slope, used in zip(slopes, valid, strict=True)],
        }

    def finish(self, experiment_record):
        if self._window != len(self._schedule):
            raise ValueError(f"incomplete luminance acquisition: {self._window} of {len(self._schedule)} windows")
        experiment_photons = experiment_record["stimulus"]["common_estimated_photons_per_s_per_receptor"]
        if (experiment_record["source"]["doi"] != EXPERIMENT_DOI
                or not np.array_equal(self._photons, experiment_photons)):
            raise ValueError("the source and the five photometric levels must match the pinned Gür comparison")
        experiment = experiment_record["registered_contrasts"]
        log_photons = np.log10(self._photons)
        centered = log_photons - log_photons.mean()
        weights = centered / (centered @ centered)
        observers = {name: self._observer(index, weights) for index, name in enumerate(
            ("positive_voltage_causal_proxy", "signed_voltage"))}
        for observer in observers.values():
            model = observer["contrast"]
            observer["model_minus_experiment"] = (
                {key: model[key] - experiment[key]["estimate"] for key in model} if model is not None else None
            )
        anatomical_match = sum(all(len(ids) for ids in column.values()) for column in self._groups.values())
        return {
            "schema": "mukha.gur-luminance-readout.v1",
            "scope": "one engineering sweep and descriptive comparison to biological fly cohorts",
            "window_duration_ms": EPOCH_MS,
            "sample_period_ms": self._sample_ms,
            "sample_stride_ticks": self._stride,
            "samples_per_window": self._samples_per_epoch,
            "first_sample_tick": self._first_tick,
            "last_sample_tick": self._next_tick - self._stride,
            "prehistory_samples": self._prehistory_samples,
            "windows_in_order": self._schedule,
            "luminance_photons_per_s_per_receptor": self._photons.tolist(),
            "voltage_reference_mv_by_body": self._reference.tolist(),
            "body_ids": self.body_ids.tolist(),
            "f1_frequency_hz": FREQUENCY_HZ,
            "f1_floor_mv": F1_FLOOR_MV,
            "f1_definition": "two-sided 2/N amplitude at 1 Hz after subtracting the 4-s window mean and applying a symmetric Blackman window",
            "calcium_proxy_tau_ms": CALCIUM_PROXY_TAU_MS,
            "calcium_proxy_definition": "one causal unity-gain exponential on max(0, V - common Vref), no resets between windows; voltage-derived mV",
            "normalization": "divide each body's F1 by its peak across all five drift levels if above the numerical floor; mean within column then mean over columns shared by all four types",
            "anatomical_column_count": len(self._groups),
            "anatomical_four_type_columns": int(anatomical_match),
            "anatomical_body_ids_by_column": {
                label: {family: self.body_ids[ids].tolist() for family, ids in column.items()}
                for label, column in self._groups.items()
            },
            "experimental_doi": EXPERIMENT_DOI,
            "experimental_fly_contrasts": experiment,
            "observer_results": observers,
            "limitations": [
                "Somatic voltage and the common causal proxy cannot measure terminal calcium, fluorescence or release.",
                "Each level is sampled once. Epoch order and blank luminance can influence the estimates.",
                "The experimental interval describes variation across flies. It is not a tolerance for this model.",
                "A column is a structural averaging unit within the reconstructed specimen.",
            ],
            "biological_acceptance": False,
        }
