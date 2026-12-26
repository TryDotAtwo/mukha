"""Check geometric transfer of two male Mi1 M10 sites to Zhao et al.'s ray map."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rdata
from scipy.interpolate import RBFInterpolator


# Unique presynaptic sites, same optic column, primary ME(R), layer M10,
# both confidence values >= 0.5. Coordinates are MaleCNS native 8 nm voxels.
TARGETS = (
    {"r8y": 231360, "column": [29, 29], "mi1": 44729, "sites": 59,
     "mi1_voxel": [17271, 23993, 36370]},
    {"r8y": 192346, "column": [18, 25], "mi1": 38133, "sites": 54,
     "mi1_voxel": [18502, 31154.5, 32954.5]},
)


def map_rays(source: np.ndarray, target: np.ndarray, points: np.ndarray) -> np.ndarray:
    return RBFInterpolator(source, target, kernel="thin_plate_spline", degree=1)(points)


def check(landmarks: Path, eye_map: Path) -> dict:
    template = np.loadtxt(landmarks, delimiter=",", skiprows=1) / 1000
    fafb, male = template[:, :3], template[:, 3:]
    eye = rdata.read_rda(eye_map)
    points = np.asarray(eye["med_xyz"]) / 1000
    rays = np.asarray(eye["ucl_rot_sm"])
    eye_rows = np.asarray(eye["eyemap"], dtype=int)
    if points.shape != rays.shape or points.shape != (778, 3) or eye_rows.shape != (778, 2):
        raise ValueError("expected 778 observed, paired Mi1 locations and viewing directions")
    if not np.allclose(np.linalg.norm(rays, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("expected unit viewing directions")

    # Evaluate both transform directions independently. Hold out every fourth
    # published landmark in each fold and measure errors near each target.
    query = np.array([r["mi1_voxel"] for r in TARGETS]) * 0.008
    forward = map_rays(fafb, male, points)
    inverse = map_rays(male, fafb, query)
    fold_id = np.arange(len(template)) % 4
    residual = np.empty(len(template))
    fold_candidates = []
    for fold in range(4):
        train = fold_id != fold
        held = map_rays(fafb[train], male[train], fafb[~train])
        residual[~train] = np.linalg.norm(held - male[~train], axis=1)
        fold_points = map_rays(fafb[train], male[train], points)
        fold_candidates.append(np.argmin(np.linalg.norm(fold_points[None, :] - query[:, None], axis=2), axis=1))

    results = []
    for index, target in enumerate(TARGETS):
        distance = np.linalg.norm(forward - query[index], axis=1)
        nearest = np.argsort(distance, kind="stable")[:5]
        nearby = np.argsort(np.linalg.norm(male - query[index], axis=1), kind="stable")[:20]
        local_p90 = float(np.quantile(residual[nearby], 0.90))
        inverse_row = int(np.argmin(np.linalg.norm(points - inverse[index], axis=1)))
        folds = [int(f[index]) for f in fold_candidates]
        margin = float(distance[nearest[1]] - distance[nearest[0]])
        evaluated = set(nearest) | {inverse_row, *folds}
        candidates = []
        for row in sorted(evaluated, key=lambda row: (distance[row], row)):
            forward_ray, left, up = rays[row]
            candidates.append({
                "fafb_mi1_author_row": int(eye_rows[row, 0]),
                "right_lens_author_row": int(eye_rows[row, 1]),
                "distance_um_forward": float(distance[row]),
                "ray_forward_left_up": rays[row].tolist(),
                "azimuth_deg": float(np.degrees(np.arctan2(left, forward_ray))),
                "elevation_deg": float(np.degrees(np.arcsin(np.clip(up, -1, 1)))),
            })
        results.append({
            **target,
            "candidate_rays": candidates,
            "inverse_lens_author_row": int(eye_rows[inverse_row, 1]),
            "fold_lens_author_rows": [int(eye_rows[row, 1]) for row in folds],
            "nearest_landmark_um": float(np.linalg.norm(male[nearby[0]] - query[index])),
            "nearby_held_out_p90_um": local_p90,
            "distance_gap_um": margin,
            # Two competing distances can move in opposite directions. This is
            # a resolution screen against observed errors, not a confidence interval.
            "resolves_one_ray": bool(margin > 2 * local_p90 and inverse_row == nearest[0]
                                     and all(row == nearest[0] for row in folds)),
        })
    return {
        "scope": "geometric_candidate_screen_cross_specimen_not_neural_input",
        "landmarks": len(template),
        "landmarks_sha256": hashlib.sha256(landmarks.read_bytes()).hexdigest(),
        "eyemap_sha256": hashlib.sha256(eye_map.read_bytes()).hexdigest(),
        "method": "forward/inverse 3D thin-plate interpolation; four index-modulo folds; 20 nearest landmarks",
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--eye-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.landmarks, args.eye_map)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
