"""Split and read pinned Gruntman, Romani & Reiser T5 source data."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy.io import loadmat


SOURCE_REVISION = "fe52053dda84d49a124e6c1f141dd461eba9630c"
ONSET_MS = 25.0
MINIMAL_TAIL_MS = 75.0
KINDS = {0: ("single_bar", "sb"), 3: ("moving_bar", "mb"), 4: ("minimal_motion", "mm")}


@dataclass(frozen=True)
class Condition:
    condition_id: int
    kind: str
    source_index: int
    time_ms: np.ndarray
    width: int
    duration_ms: float
    positions: tuple[int, ...]
    direction: int | None
    windows_ms: tuple[tuple[float, float], ...]
    intervals: tuple[tuple[int, float, float], ...]
    nominal_delay_ms: float | None = None
    speed_corrected: bool | None = None

    @property
    def stimulus_onset_ms(self) -> float:
        return min(start for _, start, _ in self.intervals)

    @property
    def stimulus_end_ms(self) -> float:
        return max(stop for _, _, stop in self.intervals)

    @property
    def delay_ms(self) -> float | None:
        return self.windows_ms[1][0] - self.windows_ms[0][0] if self.kind == "minimal_motion" else None

    @property
    def flash_gap_ms(self) -> float | None:
        return self.windows_ms[1][0] - self.windows_ms[0][1] if self.kind == "minimal_motion" else None


@dataclass(frozen=True)
class CellProtocol:
    cell_id: int
    split: str
    sha256: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class RecordedCell:
    protocol: CellProtocol
    responses: Mapping[int, np.ndarray]

    @property
    def conditions(self) -> tuple[Condition, ...]:
        return self.protocol.conditions


@dataclass(frozen=True)
class PredictionContract:
    cell_id: int
    source_sha256: str
    model_sha256: str
    prediction_sha256: str
    responses: Mapping[int, np.ndarray]

    def receipt(self) -> dict:
        return {
            "cell_id": self.cell_id,
            "source_revision": SOURCE_REVISION,
            "source_sha256": self.source_sha256,
            "model_sha256": self.model_sha256,
            "prediction_sha256": self.prediction_sha256,
            "condition_ids": list(self.responses),
            "moving_score": "pre-25-ms mean; Hazen q=.995 during stimulus; direction 1 minus 0",
            "strong_pair_min_mv": 0.5,
            "minimal_score": "pre-25-ms mean; Hazen q=.995 stimulus to final offset plus 75 ms; "
                             "isolated-sum excess uses second-flash onset to offset plus 75 ms",
        }


def _int(value) -> int:
    integer = int(value)
    if value != integer:
        raise ValueError(f"nonintegral source value {value!r}")
    return integer


def _readonly_vector(values) -> np.ndarray:
    array = np.asarray(values, dtype="<f8")
    if array.ndim != 1 or not np.isfinite(array).all() or not len(array):
        raise ValueError("expected a finite, nonempty vector")
    return np.frombuffer(array.tobytes(), dtype="<f8")


def _file(path, cell_id: int, split: str) -> Path:
    if split not in {"calibration", "heldout"} or not 1 <= cell_id <= 17:
        raise ValueError("expected calibration/heldout split and source cell 1–17")
    suffix = "spfr" if split == "calibration" else "all"
    path = Path(path)
    expected = f"data_cell_{cell_id}_{suffix}.mat"
    if path.name != expected:
        raise ValueError(f"expected author source file {expected}, got {path.name}")
    return path


def _flash_intervals(positions, width, windows):
    by_pixel = defaultdict(list)
    for edge, window in zip(positions, windows, strict=True):
        for pixel in range(edge - width + 1, edge + 1):
            by_pixel[pixel].append(window)
    result = []
    for pixel, times in sorted(by_pixel.items()):
        merged = []
        for start, stop in sorted(times):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
            else:
                merged.append((start, stop))
        result.extend((pixel, start, stop) for start, stop in merged)
    return tuple(result)


def _condition(p, row, index, code, time):
    kind, short = KINDS[code]
    width = _int(p[f"width_{short}"][index])
    duration = float(p[f"duration_{short}"][index])
    if not 1 <= width <= 4 or not np.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid stimulus width/duration for row {row}")
    direction = nominal_delay = corrected = None
    if code == 0:
        positions = (_int(p["location_sb"][index]),)
        windows = ((ONSET_MS, ONSET_MS + duration),)
        intervals = _flash_intervals(positions, width, windows)
    elif code == 3:
        direction = _int(p["direction_mb"][index])
        positions = tuple(map(_int, np.ravel(p["pos_mb"])))
        if direction not in (0, 1) or any(b - a != 1 for a, b in zip(positions, positions[1:])):
            raise ValueError(f"invalid moving-bar direction or grid for row {row}")
        traversal = positions if direction == 1 else positions[::-1]
        intervals = tuple((pixel, ONSET_MS + step * duration, ONSET_MS + (step + width) * duration)
                          for step, pixel in enumerate(traversal))
        windows = ((ONSET_MS, ONSET_MS + (len(positions) + width - 1) * duration),)
    else:
        positions = (_int(p["fb_pos_mm"][index]), _int(p["sb_pos_mm"][index]))
        windows = tuple((ONSET_MS + float(start), ONSET_MS + float(stop)) for start, stop in (
            (p["fbton_mm"], p["fbtoff_mm"][index]),
            (p["sbton_mm"][index], p["sbtoff_mm"][index]),
        ))
        intervals = _flash_intervals(positions, width, windows)
        nominal_delay = float(p["timeDiff_mm"][index])
        corrected = bool(_int(p["speedCor_mm"][index]))
    grid = set(map(_int, p["xx"]))
    if not intervals or any(pixel not in grid for pixel, _, _ in intervals):
        raise ValueError(f"invalid illuminated pixel grid for row {row}")
    if any(not np.isfinite([a, b]).all() or a >= b for a, b in windows):
        raise ValueError(f"invalid stimulus window for row {row}")
    if len(time) < 2 or not np.all(np.diff(time) > 0) or time[0] >= ONSET_MS:
        raise ValueError(f"invalid source time axis for row {row}")
    return Condition(row, kind, index, time, width, duration, positions, direction,
                     windows, intervals, nominal_delay, corrected)


def _inspect(payload: bytes, cell_id: int, split: str) -> CellProtocol:
    p = loadmat(BytesIO(payload), variable_names=["p"], simplify_cells=True)["p"]
    counts = defaultdict(int)
    conditions = []
    for row, (raw_code, time) in enumerate(zip(p["protocol"], p["t"], strict=True)):
        code = _int(raw_code)
        index = counts[code]
        counts[code] += 1
        if code not in range(5):
            raise ValueError(f"unknown source protocol {code}")
        calibration = split == "calibration"
        if calibration and code != 0:
            raise ValueError("unexpected non-stationary protocol in _spfr")
        if ((calibration and _int(p["width_sb"][index]) == 2)
                or (not calibration and code in (3, 4))):
            conditions.append(_condition(p, row, index, code, _readonly_vector(time)))
    expected_kinds = {"single_bar"} if split == "calibration" else {"moving_bar", "minimal_motion"}
    if {condition.kind for condition in conditions} != expected_kinds:
        raise ValueError(f"missing source conditions for {split}")
    return CellProtocol(cell_id, split, sha256(payload).hexdigest(), tuple(conditions))


def inspect_mat(path, *, cell_id: int, split: str) -> CellProtocol:
    """Read and expand p metadata only. No d response field is deserialized."""
    return _inspect(_file(path, cell_id, split).read_bytes(), cell_id, split)


def _read_responses(payload: bytes, protocol: CellProtocol) -> RecordedCell:
    d = loadmat(BytesIO(payload), variable_names=["d"], simplify_cells=True)["d"]
    suffixes = {kind: suffix for kind, suffix in KINDS.values()}
    responses = {}
    for condition in protocol.conditions:
        suffix = suffixes[condition.kind]
        start = _int(d[f"ind_ref1_{suffix}"][condition.source_index]) - 1
        stop = _int(d[f"ind_ref2_{suffix}"][condition.source_index])
        voltage = d[f"vm_all_{suffix}"]
        if not 0 <= start < stop <= len(voltage) or stop - start != len(condition.time_ms):
            raise ValueError(f"invalid MATLAB trace bounds in condition {condition.condition_id}")
        responses[condition.condition_id] = _readonly_vector(voltage[start:stop])
    return RecordedCell(protocol, MappingProxyType(responses))


def load_calibration(path, *, cell_id: int) -> RecordedCell:
    """Load deposited width-2 static responses without altering the mV baseline."""
    payload = _file(path, cell_id, "calibration").read_bytes()
    return _read_responses(payload, _inspect(payload, cell_id, "calibration"))


def freeze_predictions(protocol: CellProtocol, predictions_mv: Mapping[int, np.ndarray], *,
                       model_sha256: str) -> PredictionContract:
    if protocol.split != "heldout" or set(predictions_mv) != {c.condition_id for c in protocol.conditions}:
        raise ValueError("predictions must cover exactly the metadata-only heldout protocol")
    if len(model_sha256) != 64 or any(c not in "0123456789abcdef" for c in model_sha256):
        raise ValueError("model_sha256 must identify a frozen model artifact")
    responses = {}
    digest = sha256()
    for condition in protocol.conditions:
        row = condition.condition_id
        voltage = _readonly_vector(predictions_mv[row])
        if voltage.shape != condition.time_ms.shape:
            raise ValueError(f"prediction {row} differs from the native time grid")
        responses[row] = voltage
        digest.update(f"{row}:{len(voltage)}\n".encode("ascii"))
        digest.update(memoryview(voltage))
    return PredictionContract(protocol.cell_id, protocol.sha256, model_sha256, digest.hexdigest(),
                              MappingProxyType(responses))


def _check_prediction(protocol, prediction_contract) -> None:
    if (protocol.split != "heldout" or not isinstance(prediction_contract, PredictionContract)
            or prediction_contract.cell_id != protocol.cell_id
            or prediction_contract.source_sha256 != protocol.sha256
            or set(prediction_contract.responses) != {c.condition_id for c in protocol.conditions}):
        raise ValueError("heldout reading requires frozen predictions for this exact source protocol")


def load_heldout(path, *, protocol: CellProtocol, prediction_contract: PredictionContract) -> RecordedCell:
    """Read moving/minimal responses after the caller freezes model and predictions."""
    _check_prediction(protocol, prediction_contract)
    payload = _file(path, protocol.cell_id, "heldout").read_bytes()
    if sha256(payload).hexdigest() != protocol.sha256:
        raise ValueError("heldout source bytes changed since metadata inspection")
    return _read_responses(payload, protocol)


def baseline_relative_mv(time_ms, voltage_mv, *, onset_ms=ONSET_MS) -> np.ndarray:
    baseline = time_ms < onset_ms
    if not np.any(baseline) or time_ms.shape != voltage_mv.shape:
        raise ValueError("trace must match the native time axis and include a baseline")
    return voltage_mv - np.mean(voltage_mv[baseline])


def isolated_flash_sums(calibration: RecordedCell, protocol: CellProtocol) -> dict[int, np.ndarray]:
    """Return matched static linear nulls on each minimal-motion time axis.

    Positions, widths, and durations must match within the same recorded cell.
    Interpolate shifted, baseline-relative static traces. Pad with zero before
    their recorded support and outside the scoring window; omit a row if its
    scoring window lacks a recorded tail.
    """
    if (calibration.protocol.split != "calibration" or protocol.split != "heldout"
            or calibration.protocol.cell_id != protocol.cell_id):
        raise ValueError("expected calibration and heldout metadata for one source cell")
    static = defaultdict(list)
    for condition in calibration.conditions:
        key = (condition.width, condition.positions[0], condition.duration_ms)
        voltage = baseline_relative_mv(condition.time_ms, calibration.responses[condition.condition_id])
        static[key].append((condition.time_ms, voltage))
    sums = {}
    for condition in protocol.conditions:
        if condition.kind != "minimal_motion":
            continue
        time = condition.time_ms
        through = time[time <= condition.stimulus_end_ms + MINIMAL_TAIL_MS][-1]
        components = []
        for pixel, (start, stop) in zip(condition.positions, condition.windows_ms, strict=True):
            shifted = time - start + ONSET_MS
            recorded = static[(condition.width, pixel, stop - start)]
            shifted_through = through - start + ONSET_MS
            traces = [np.interp(shifted, samples, voltage, left=0., right=0.)
                      for samples, voltage in recorded if shifted_through <= samples[-1]]
            if not traces:
                break
            components.append(np.mean(traces, axis=0))
        if len(components) == 2:
            sums[condition.condition_id] = sum(components)
    return sums


def _peak(condition, voltage, tail=0.0, *, start=None, stop=None) -> float:
    time = condition.time_ms
    start = condition.stimulus_onset_ms if start is None else start
    stop = condition.stimulus_end_ms if stop is None else stop
    during = (time >= start) & (time <= stop + tail)
    if not np.any(during):
        raise ValueError(f"no response-window samples for condition {condition.condition_id}")
    return float(np.quantile(voltage[during], 0.995, method="hazen"))


def _pair(both, forward, reverse, conditions):
    a, b = (np.mean([both[row][column] for row in forward])
            - np.mean([both[row][column] for row in reverse]) for column in (0, 1))
    return {**conditions, "forward_rows": forward, "reverse_rows": reverse,
            "observed_contrast_mv": float(a), "predicted_contrast_mv": float(b),
            "absolute_error_mv": float(abs(a - b)), "strong": bool(abs(a) >= 0.5),
            "concordant_sign": bool(a * b > 0)}


def score_heldout(recorded: RecordedCell, prediction_contract: PredictionContract, *,
                  linear_reference_mv: Mapping[int, np.ndarray] | None = None) -> dict:
    """Score native-grid traces and within-cell reversed direction contrasts."""
    _check_prediction(recorded.protocol, prediction_contract)
    peaks, rows = {}, []
    moving, minimal = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for condition in recorded.conditions:
        row = condition.condition_id
        time = condition.time_ms
        actual = baseline_relative_mv(time, recorded.responses[row])
        predicted = baseline_relative_mv(time, prediction_contract.responses[row])
        tail = MINIMAL_TAIL_MS if condition.kind == "minimal_motion" else 0.0
        peaks[row] = (_peak(condition, actual, tail), _peak(condition, predicted, tail))
        entry = {"condition_id": row, "kind": condition.kind, "width": condition.width,
                 "duration_ms": condition.duration_ms, "direction": condition.direction,
                 "positions": condition.positions, "windows_ms": condition.windows_ms,
                 "observed_peak_mv": peaks[row][0], "predicted_peak_mv": peaks[row][1],
                 "rmse_mv": float(np.sqrt(np.mean((actual - predicted) ** 2)))}
        if condition.kind == "moving_bar":
            key = (condition.width, condition.duration_ms, condition.positions)
            moving[key][condition.direction].append(row)
        else:
            first, second = condition.positions
            (a, b), (c, d) = condition.windows_ms
            if first != second and np.isclose(b - a, d - c, rtol=0, atol=1e-9):
                key = (condition.width, tuple(sorted(condition.positions)), condition.windows_ms)
                minimal[key][int(first < second)].append(row)
            if linear_reference_mv is not None and row in linear_reference_mv:
                linear = baseline_relative_mv(time, _readonly_vector(linear_reference_mv[row]))
                peak_window = {"start": c, "stop": d}
                linear_peak = _peak(condition, linear, tail, **peak_window)
                second_actual = _peak(condition, actual, tail, **peak_window)
                second_predict = _peak(condition, predicted, tail, **peak_window)
                entry.update(linear_peak_mv=linear_peak,
                             observed_second_peak_mv=second_actual,
                             predicted_second_peak_mv=second_predict,
                             observed_excess_mv=second_actual - linear_peak,
                             predicted_excess_mv=second_predict - linear_peak,
                             overlapping_flash_positions=abs(first - second) < condition.width)
        rows.append(entry)
    moving_pairs = [_pair(peaks, group[1], group[0], {"width": w, "duration_ms": d, "positions": p})
                    for (w, d, p), group in moving.items() if set(group) == {0, 1}]
    minimal_pairs = [_pair(peaks, group[1], group[0], {"width": w, "positions": p, "windows_ms": t})
                     for (w, p, t), group in minimal.items() if set(group) == {0, 1}]
    strong = [pair for pair in moving_pairs if pair["strong"]]
    return {"cell_id": recorded.protocol.cell_id, "conditions": rows,
            "moving_pairs": moving_pairs, "minimal_pairs": minimal_pairs,
            "moving_strong_pairs": len(strong),
            "moving_strong_sign_correct": sum(pair["concordant_sign"] for pair in strong),
            "moving_pair_mae_mv": float(np.mean([p["absolute_error_mv"] for p in moving_pairs]))
            if moving_pairs else None}
