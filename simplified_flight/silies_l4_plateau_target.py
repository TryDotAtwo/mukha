"""Reproduce the L4 plateau contrast from the published Fig. 3 mean paths."""

import argparse
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np


PDF_SHA256 = "d9bf5a9de3473a807933ef9d1267a15ba557c7bd7e84c85b2907147144769023"
PANELS = {
    "F": (26, 76, 78, {"Rh1>shi^ts": (45, 86, 5), "UAS-shi^ts/+": (42, 18, 5), "WT": (39, 165, 12)}),
    "G": (96, 84, 86, {"L2>shi^ts": (32, 48, 10), "UAS-shi^ts/+": (30, 18, 5)}),
}


def window_center(rect):
    return (rect.x0 + rect.x1) / 2


def mean_y(points, center, half_width):
    x, y = points.T
    left, right = center - half_width, center + half_width
    if not x[0] <= left < right <= x[-1]:
        raise ValueError("Stimulus window is outside the mean path")
    internal = (x > left) & (x < right)
    sample_x = np.concatenate(([left], x[internal], [right]))
    sample_y = np.concatenate((np.interp([left], x, y), y[internal], np.interp([right], x, y)))
    return float(np.sum(np.diff(sample_x) * (sample_y[1:] + sample_y[:-1]) / 2) / (right - left))


def mean_path_points(path, name):
    if path["type"] != "s" or any(item[0] != "l" for item in path["items"]):
        raise ValueError(f"Expected an unfilled mean polyline for {name}")
    segments = np.array([(tuple(start), tuple(end)) for _, start, end in path["items"]])
    if not np.allclose(segments[1:, 0], segments[:-1, 1], rtol=0, atol=0.002):
        raise ValueError(f"Discontinuous mean path for {name}")
    points = np.vstack((segments[0, 0], segments[:, 1]))
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError(f"Nonmonotonic time coordinates for {name}")
    return points


def panel_result(drawings, scale_index, dark_index, light_index, groups):
    scale_path = drawings[scale_index]
    dark, light = (drawings[index]["rect"] for index in (dark_index, light_index))
    half_width = (window_center(light) - window_center(dark)) / 4
    vertical_calibration = 0.05 / scale_path["rect"].height
    # Vary the common horizontal registration across the bar overlap.
    offsets = np.linspace(light.x0 - dark.x1, dark.x1 - light.x0, 33)
    values, result = {}, {}
    for name, (index, roi_count, fly_count) in groups.items():
        points = mean_path_points(drawings[index], name)
        delta = np.array([
            mean_y(points, window_center(dark) + offset, half_width)
            - mean_y(points, window_center(light) + offset, half_width)
            for offset in offsets
        ]) * vertical_calibration
        values[name] = delta
        result[name] = {
            "roi": roi_count,
            "flies": fly_count,
            "mean_path_index": index,
            "on_minus_off_delta_r_over_r": float(delta[len(delta) // 2]),
            "registration_sensitivity": [float(delta.min()), float(delta.max())],
        }
    for name, delta in values.items():
        ratio = delta / values["UAS-shi^ts/+"]
        result[name]["ratio_to_genetic_control"] = float(ratio[len(ratio) // 2])
        result[name]["ratio_registration_sensitivity"] = [float(ratio.min()), float(ratio.max())]
    return {"window_half_width_pdf_pt": half_width, "groups": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published_pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.published_pdf.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        raise ValueError("Expected exact publisher PDF linked by the authors' UMGC lab")
    with fitz.open(args.published_pdf) as pdf:
        drawings = pdf[4].get_drawings()
    payload = {
        "figure": "Silies et al. 2013 Figure 3F-G, p. 115",
        "source_doi": "10.1016/j.neuron.2013.04.029",
        "source_pdf_sha256": digest,
        "source_link_page": "https://umgc-il.umn.edu/publications",
        "source_pdf_download": "https://drive.google.com/uc?export=download&id=1PIF7AjARus1Vsa_ziRESzVXQjqOax14x",
        "source_pdf_page_index": 4,
        "scope": "Vector mean paths, central one second of second light and preceding dark blocks; TN-XXL terminal calcium ratio",
        "uncertainty": "Common window translation within bar overlap only; published shading is SEM; fly-level uncertainty cannot be recovered",
        "panels": {name: panel_result(drawings, *selection) for name, selection in PANELS.items()},
    }
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
