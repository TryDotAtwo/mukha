"""Replay saved panel frames through the two exact R8y→Mi15 contact pairs."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from math import expm1, isclose
from pathlib import Path

import numpy as np

from .flight_vision import _EyeSampler
from .r8_er2_structural import GRAPH_FILES, GRAPH_SHA256, sha256


ANGLES = (-18, -9, 0, 9, 18)
OFFSETS_DEG = (-2, 0, 2)
DT_MS = .1
WIDTH_MS = 120
TAIL_MS = 240
SHIFT_MS = 20
R8Y = (231360, 192346)
MI15 = (126639, 122042)
CONTACT_UNIT = 32
FRAME_SHA256 = "c3b07022822a7d4376649a5b8d808835460159123a7347a7aa5de6f178aeebce"
REGISTRATION_SHA256 = "1dc96d18adf30f5dbc90b5acaaa84a6f1dac61455aa62ecae87c23e60ea0ce08"
PANEL_REPORT_SHA256 = "d3d64a5fcb0382d7551bcf543fbdaa5b8ded72737c867ef8ec0697f67503a0c4"
ARRAYS = ("body_ids.npy", "indptr.npy", "indices.npy", "synapse_counts.npy")
EXPECTED_EDGES = [(16933450, 231360, 126639, 17), (16686627, 192346, 122042, 32)]


@dataclass(frozen=True)
class Kinetics:
    retina_ms: float = 20
    synapse_ms: float = 5
    delay_ms: float = 1


def _ticks(ms, dt_ms):
    count = round(ms / dt_ms)
    if count < 0 or not isclose(count * dt_ms, ms, rel_tol=0, abs_tol=1e-9):
        raise ValueError("sample, hold and delay times must be on the tick grid")
    return count


def unit_pulse(kinetics=Kinetics(), *, dt_ms=DT_MS, onset_ms=0):
    """Return unit luminance response about a tonic neutral equilibrium.

    Each low-pass stage uses its exact independent ZOH recurrence. Delay is an
    integer input queue. A first nonzero Mi15 sample is at delay + dt.
    """
    if not all(np.isfinite(value) and value > 0 for value in (*asdict(kinetics).values(), dt_ms)):
        raise ValueError("kinetics and time step must be finite and positive")
    onset, width, tail, delay = (_ticks(value, dt_ms) for value in
                                  (onset_ms, WIDTH_MS, TAIL_MS, kinetics.delay_ms))
    retina = np.zeros(onset + width + tail + 1)
    synapse = np.zeros_like(retina)
    retina_fraction = -expm1(-dt_ms / kinetics.retina_ms)
    synapse_fraction = -expm1(-dt_ms / kinetics.synapse_ms)
    for tick in range(1, len(retina)):
        light = float(onset < tick <= onset + width)
        retina[tick] = retina[tick - 1] + retina_fraction * (light - retina[tick - 1])
        arrived = retina[max(0, tick - delay)]
        synapse[tick] = synapse[tick - 1] + synapse_fraction * (arrived - synapse[tick - 1])
    return retina, synapse


def _timing(kinetics, dt_ms):
    retina, synapse = unit_pulse(kinetics, dt_ms=dt_ms)
    _, delayed = unit_pulse(kinetics, dt_ms=dt_ms, onset_ms=SHIFT_MS)
    shift = _ticks(SHIFT_MS, dt_ms)
    first_r8 = int(np.flatnonzero(retina)[0])
    first_mi15 = int(np.flatnonzero(synapse)[0])
    peak_20 = synapse[_ticks(20, dt_ms)]
    peak_120 = synapse[_ticks(WIDTH_MS, dt_ms)]
    tail_240 = synapse[-1]
    if (first_r8 != 1 or first_mi15 != _ticks(kinetics.delay_ms, dt_ms) + 1 or
            np.any(delayed[:shift]) or not np.array_equal(synapse, delayed[shift:]) or
            not 0 < peak_20 < peak_120 <= 1 or not 0 <= tail_240 < peak_120):
        raise AssertionError("failed pulse arrival, time-shift, or washout control")
    return synapse, {
        "first_r8_ms": first_r8 * dt_ms, "first_mi15_ms": first_mi15 * dt_ms,
        "onset_shift_ms": SHIFT_MS, "shifted_trace_exact": True,
        "at_20_ms": float(peak_20), "at_120_ms": float(peak_120),
        "peak_ms": int(synapse.argmax()) * dt_ms,
        "at_120_plus_240_ms": float(tail_240),
    }


def exact_pairs(graph: Path):
    hashes = {name: sha256(graph / name) for name in ARRAYS}
    if any(digest != GRAPH_FILES[name] for name, digest in hashes.items()):
        raise ValueError("graph bytes differ from pinned MaleCNS inputs")
    ids, row, col, counts = (np.load(graph / name, mmap_mode="r") for name in ARRAYS)
    sources = np.searchsorted(ids, R8Y)
    targets = np.searchsorted(ids, MI15)
    if not np.array_equal(ids[sources], R8Y) or not np.array_equal(ids[targets], MI15):
        raise ValueError("pinned body IDs are absent")
    edges, totals = [], []
    for target in targets:
        start, stop = map(int, row[target:target + 2])
        totals.append(int(counts[start:stop].sum()))
        for offset in np.flatnonzero(np.isin(col[start:stop], sources)):
            ix = start + int(offset)
            edges.append((ix, int(ids[col[ix]]), int(ids[target]), int(counts[ix])))
    if edges != EXPECTED_EDGES or totals != [130, 184]:
        raise ValueError("unexpected direct R8y→Mi15 contacts")
    return edges, totals, hashes


def panel_samples(registration: dict, frames: dict):
    """Recompute both ray banks from recorded frames and the geometric receipt."""
    if registration["scope"] != "geometric_candidate_screen_cross_specimen_not_neural_input":
        raise ValueError("unexpected geometry source")
    entries = {body["r8y"]: body["candidate_rays"] for body in registration["results"]}
    offsets = np.array(tuple(product(OFFSETS_DEG, repeat=2)))
    lens_ids, samplers = [], []
    for body in R8Y:
        rays = entries[body]
        lens_ids.append([row["right_lens_author_row"] for row in rays])
        angles = np.array([(row["azimuth_deg"], row["elevation_deg"]) for row in rays])
        if angles.shape != (5, 2) or not np.isfinite(angles).all():
            raise ValueError("expected five finite optical candidate rays per R8y body")
        samplers.append(_EyeSampler((angles[:, None, :] + offsets).reshape(-1, 2), (96, 192, 3)))
    samples = {key: [] for key in ("rgb_mean", "red_only", "green_only", "blue_only")}
    for angle in ANGLES:
        frame = frames[f"angle_{angle:+d}"]
        if (frame.dtype != np.float32 or frame.shape != (96, 192, 3) or
                not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1):
            raise ValueError(f"invalid recorded eye frame at {angle}°")
        channels = [frame, *(np.repeat(frame[..., k:k + 1], 3, axis=-1) for k in range(3))]
        for key, image in zip(samples, channels):
            samples[key].append([sampler.sample(image) for sampler in samplers])
    return {key: np.asarray(value) for key, value in samples.items()}, lens_ids


def _by_angle(contrasts):
    rows = {}
    for angle, channels in zip(ANGLES, contrasts):
        first, second = channels
        opponent = first[:, None] - second[None, :]
        signed = opponent * np.sign(angle)
        rows[str(angle)] = {"mi15_delta_range": [[float(value.min()), float(value.max())] for value in channels],
                            "opponent_range": [float(opponent.min()), float(opponent.max())],
                            "signed_opponent_min": float(signed.min())}
    return rows


def diagnostic(samples, counts):
    """Report a held-frame engineering test without assigning membrane voltage."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.shape != (len(ANGLES), len(R8Y), 45) or not np.isfinite(samples).all():
        raise ValueError("expected finite sample bank [angle, r8y body, candidate]")
    if list(counts) != [17, 32]:
        raise ValueError("the diagnostic requires the verified native counts")
    offsets = samples - samples[ANGLES.index(0)]
    gains = np.asarray(counts, dtype=np.float64).reshape(1, 2, 1) / CONTACT_UNIT
    weighted = offsets * gains
    timeline, finite_timing = _timing(Kinetics(), DT_MS)
    half, half_timing = _timing(Kinetics(), DT_MS / 2)
    if timeline.shape != half[::2].shape:
        raise AssertionError("half-tick grid does not align to nominal time")
    half_grid_delta = float(np.max(np.abs(timeline - half[::2])))
    nominal = _by_angle(weighted * finite_timing["at_120_ms"])
    lowest = min(row["signed_opponent_min"] for angle, row in nominal.items() if angle != "0")
    neutral_exact = not np.any(weighted[ANGLES.index(0)])

    other_intact = []
    for cut in ((0, 1), (1, 0), (0, 0)):
        mask = np.reshape(cut, (1, 2, 1))
        actual = offsets * (gains * mask)
        removed, retained = mask.ravel() == 0, mask.ravel() == 1
        if np.any(actual[:, removed]) or not np.array_equal(actual[:, retained], weighted[:, retained]):
            raise AssertionError("pair cut leaks into a removed or uncut channel")
        maximum = np.max(np.abs(actual), axis=(0, 2)) * finite_timing["at_120_ms"]
        other_intact.append({"pair_mask": cut, "max_abs_delta_at_120_ms": [float(v) for v in maximum]})

    cases = []
    for retinal, synaptic, delay in product((5, 20, 80), (1, 5, 20), (.1, 1, 5)):
        kinetics = Kinetics(retinal, synaptic, delay)
        _, timing = _timing(kinetics, DT_MS)
        cases.append({"parameters_ms": asdict(kinetics), "unit_pulse": timing,
                      "minimum_signed_opponent_at_120_ms": (lowest * timing["at_120_ms"] /
                                                              finite_timing["at_120_ms"])})
    return {"kinetics_ms": asdict(Kinetics()), "unit_pulse": finite_timing,
            "dt_half": {"dt_ms": DT_MS / 2, "unit_pulse": half_timing, "aligned_max_abs_diff": half_grid_delta},
            "nominal_by_angle_at_120_ms": nominal, "nominal_minimum_signed_opponent": lowest,
            "positive_release_separates_signs": lowest > 0, "neutral_replay_exact_zero": neutral_exact,
            "negative_release_sign_check_at_120_ms": _by_angle(-weighted * finite_timing["at_120_ms"]),
            "cut_controls": other_intact, "sensitivity_cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "frames", "registration", "panel-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    fixed = ((args.frames, FRAME_SHA256), (args.registration, REGISTRATION_SHA256),
             (args.panel_report, PANEL_REPORT_SHA256))
    for path, expected in fixed:
        if sha256(path) != expected:
            raise ValueError(f"bytes differ from archived input {path}")
    edges, totals, hashes = exact_pairs(args.graph)
    with np.load(args.frames, allow_pickle=False) as frames:
        data, lens_ids = panel_samples(json.loads(args.registration.read_bytes()), frames)
    counts = [edge[-1] for edge in edges]
    result = diagnostic(data["rgb_mean"], counts)
    sample_index = ANGLES.index(0)
    scaling = np.asarray(counts).reshape(1, 2, 1) / CONTACT_UNIT * result["unit_pulse"]["at_120_ms"]
    result["rgb_axis_sensitivity_at_120_ms"] = {
        key: _by_angle((samples - samples[sample_index]) * scaling)
        for key, samples in data.items() if key != "rgb_mean"
    }
    report = {
        "scope": "Offline exact-contact conductance proxy under replay of one actual frame per hold angle",
        "graph_sha256": GRAPH_SHA256, "graph_input_sha256": hashes,
        "code_sha256": sha256(Path(__file__)), "sampler_code_sha256": sha256(Path(__file__).with_name("flight_vision.py")),
        "source_frame_tick": 2000, "source_frame_sha256": FRAME_SHA256,
        "registration_sha256": REGISTRATION_SHA256, "source_panel_report_sha256": PANEL_REPORT_SHA256,
        "source_panel_archive_revision": "b955cdba9ac31120c8294b21108b10de06ec9505",
        "candidate_lens_rows_by_r8y": list(zip(R8Y, lens_ids)), "azimuth_elevation_offsets_deg": OFFSETS_DEG,
        "edges_csr_index_pre_post_contacts": edges, "mi15_total_incoming_contacts_in_full_graph": totals,
        "edge_cut_semantics": "The two terms are exclusive in this offline projection; a live owner must remove the matching original CSR terms exactly once.",
        "observation_reference": "Neutral frame held to equilibrium, 120 ms rectangular replay of another saved frame, then return to neutral for 240 ms.",
        "readout_units": "Dimensionless delta, one unit per 32 contacts for a full-range luminance step after settling.",
        "dt_ms": DT_MS,
        "role_of_parameters": "All gain, delay and time constants are engineering assumptions and sensitivity cases, not intervals estimated from physiology.",
        "physiology": {
            "davis_2020": {"url": "https://doi.org/10.7554/eLife.50901", "observation": "R8 VAChT and Mi15 nicotinic receptors support a positive-release hypothesis; functional sign and gain at these exact contacts remain unmeasured."},
            "heath_2020": {"url": "https://doi.org/10.1016/j.cub.2019.11.075", "observation": "WT yR8 terminal calcium has positive visible and negative UV responses under the reported adapted protocol. Stored RGB frames supply no photon spectrum."},
            "garner_2024": {"url": "https://doi.org/10.1038/s41586-024-07967-z", "observation": "450 nm, 1 s spatial stimulus and ER2 calcium are downstream observations and do not measure Mi15 dynamics."},
        },
        **result,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
