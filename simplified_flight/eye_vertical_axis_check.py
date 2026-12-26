"""Compare MaleCNS author-V and legacy height maps using identical physical frames."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .embodied import EyeFrame
from .flight_vision import FlightVision, _angles_deg, _receptors
from .native_t5_check import PARENT_SHA
from .plant import GRAVITY
from .t5_cabin_grating_check import exposures


AUTHOR_COORDINATES = ("https://github.com/reiserlab/male-drosophila-visual-system-connectome-code/"
                      "blob/dbafc73124b5c96e96429cdf2a89d067cae841bc/docs/assets/column_coord.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ids", "receptor-table", "body", "asset-manifest", "parent", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.parent / "result.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError("unexpected native optical parent")
    parent = json.loads(raw)
    matches = _receptors(args.receptor_table, args.ids)
    masks = {side: np.array([row[2] == side for row in matches]) for side in ("L", "R")}
    directional = np.array([row[3:] for row in matches])
    legacy = FlightVision.from_files(args.receptor_table, args.ids)
    candidate = FlightVision.from_files(args.receptor_table, args.ids, author_vertical=True)
    if (legacy.identity != parent["projector"]["vision_identity"]
            or candidate.identity == legacy.identity or not np.array_equal(legacy.body_ids, candidate.body_ids)):
        raise ValueError("the eye map changed the enrolled bodies or legacy identity")
    cockpit = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                      right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    frames = exposures(cockpit.observe(), 0., 1)
    expected = parent["eye_pair_sha256"]["up"]
    if len(frames) != 50 or any(hashlib.sha256(pair.tobytes()).hexdigest() != identity
                                for pair, identity in zip(frames, expected)):
        raise ValueError("different retinal pixels")
    eyes = [EyeFrame(i * 200, *pair) for i, pair in enumerate(frames)]
    old, new = (np.stack([vision.project(eye)[1] for eye in eyes]) for vision in (legacy, candidate))
    measures = {}
    for side, sign in (("L", 1.), ("R", -1.)):
        mask = masks[side]
        coords = directional[mask]
        original = _angles_deg(coords, sign)
        updated = _angles_deg(coords, sign, author_vertical=True)
        by_col = dict(zip(map(tuple, coords), updated[:, 1]))
        witnesses = [(h1, h2) for h1, h2 in by_col if (h1 + 1, h2 - 1) in by_col]
        if (not np.array_equal(original[:, 0], updated[:, 0]) or not witnesses
                or not all(by_col[h1, h2] == by_col[h1 + 1, h2 - 1] for h1, h2 in witnesses)):
            raise RuntimeError("the vertical-only transform failed the authored equal-height rows")
        previous_wave, new_wave = old[:, mask], new[:, mask]
        previous_1hz, new_1hz = (np.fft.rfft(a, axis=0)[1] for a in (previous_wave, new_wave))
        observed = (np.abs(previous_1hz) > 1e-8) & (np.abs(new_1hz) > 1e-8)
        phase = np.rad2deg(np.angle(new_1hz[observed] * previous_1hz[observed].conj()))
        measures[side] = {
            "mapped_receptors": int(mask.sum()),
            "equal_height_neighbor_pairs": len(witnesses),
            "changing_receptors_legacy_candidate": [int((np.ptp(a, axis=0) > 1e-8).sum())
                                                     for a in (previous_wave, new_wave)],
            "abs_height_change_deg_p50_p90_max": np.quantile(np.abs(updated[:, 1] - original[:, 1]),
                                                          [.5, .9, 1.]).tolist(),
            "abs_phase_change_deg_p50_p90_max": np.quantile(np.abs(phase), [.5, .9, 1.]).tolist(),
            "receptors_in_phase_comparison": int(observed.sum()),
        }
    if measures["R"]["changing_receptors_legacy_candidate"] != [2078, 2078]:
        raise RuntimeError("the vertical change altered the right-eye extent of the grating")
    result = {"scope": "physical samples only; angular scale and azimuth unchanged and provisional",
              "geometry_source": AUTHOR_COORDINATES, "parent_sha256": PARENT_SHA,
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "eye_sampler_source_sha256": hashlib.sha256(Path(__file__).with_name("flight_vision.py").read_bytes()).hexdigest(),
              "legacy_sampler_identity": legacy.identity, "candidate_sampler_identity": candidate.identity,
              "measures": measures, "acceptance_of_eye_geometry": False}
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(measures, allow_nan=False))


if __name__ == "__main__":
    main()
