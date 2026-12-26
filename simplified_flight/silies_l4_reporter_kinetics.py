"""Check a conditional TN-XXL decay model against two-second L4 light steps."""

import argparse
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np

from .silies_l4_plateau_target import PANELS, PDF_SHA256, mean_path_points, mean_y, window_center


READOUT_S = np.array([0.25, 0.50, 0.75])
DECAY_S = (0.129, 0.620)


def measure_light_transition(drawings, dark_index, light_index, groups):
    dark, light = (drawings[index]["rect"] for index in (dark_index, light_index))
    points_per_second = (window_center(light) - window_center(dark)) / 2
    switch_min, switch_max = light.x0, dark.x1
    switches = np.linspace(switch_min, switch_max, 33)
    nominal_switch = switches[len(switches) // 2]
    results = {}
    for name, (index, _, _) in groups.items():
        points = mean_path_points(drawings[index], name)
        x, y = points.T
        starts = np.interp(switches, x, y)
        view = switches[:, None] + READOUT_S[None, :] * points_per_second
        observed = np.interp(view.flat, x, y).reshape(view.shape)
        late = np.array([
            mean_y(points, window_center(light) + switch - nominal_switch, points_per_second / 2)
            for switch in switches
        ])
        if np.any(late <= starts):
            raise ValueError(f"Expected a negative optical response to light for {name}")
        # PDF y increases as R decreases. In the normalized y coordinate the
        # observer starts at 0 and the measured late mean is 1.
        fraction = (observed - starts[:, None]) / (late - starts)[:, None]
        models = {}
        for tau in DECAY_S:
            monotonic_max = -np.expm1(-READOUT_S / tau)
            required = np.maximum(0, fraction / monotonic_max - 1)
            across_readouts = required.max(axis=1)
            models[str(tau)] = {
                "monotonic_max_fraction": monotonic_max.tolist(),
                "nominal_required_drive_excess": required[len(switches) // 2].tolist(),
                "min_required_drive_excess_across_sampled_registrations": float(across_readouts.min()),
            }
        results[name] = {
            "nominal_fraction": fraction[len(switches) // 2].tolist(),
            "fraction_min": fraction.min(axis=0).tolist(),
            "fraction_max": fraction.max(axis=0).tolist(),
            "models": models,
        }
    return {"switch_overlap_s": (switch_max - switch_min) / points_per_second, "groups": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published_pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.published_pdf.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        raise ValueError("Expected the publisher PDF pinned by the plateau extraction")
    with fitz.open(args.published_pdf) as pdf:
        drawings = pdf[4].get_drawings()
    payload = {
        "source_pdf_sha256": digest,
        "figure": "Silies et al. 2013 Figure 3F-G, second dark-to-light transition",
        "decay_reference": "https://doi.org/10.1016/j.bpj.2012.03.065",
        "model": "tau * dy/dt = u(t) - y; y(0) = 0; mean(y in late window) = 1; u(t) <= 1 + excess",
        "scope": "Conditional effective optical reporter; purified TN-XXL off times are sensitivity points, not L4 fits. No raw traces or between-fly uncertainty.",
        "readouts_after_switch_s": READOUT_S.tolist(),
        "panels": {
            name: measure_light_transition(drawings, dark, light, groups)
            for name, (_, dark, light, groups) in PANELS.items()
        },
    }
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
