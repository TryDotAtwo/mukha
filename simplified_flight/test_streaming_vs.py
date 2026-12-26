"""Compare the streaming observer with the frozen array solver on true RGB steps."""

import argparse
import json
from pathlib import Path

import numpy as np

from .flight_vision import _EyeSampler
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population
from .vs_population_check import FIXED_RATIO, SHAPE, drives, vs_voltage


def check(bundle, parent):
    rays, population, parent_sha = accepted_population(bundle, parent)
    sampler = _EyeSampler(rays, SHAPE)
    # One held image, followed by opposite velocities and unequal segmentation.
    # The split lies inside an exposure once the detector is already in motion.
    elevation = 90. - (np.arange(SHAPE[0]) + .5) * (180. / SHAPE[0])
    exposures = [(17., 160)]
    for sign in (-1, 1):
        exposures.extend((17. + sign * frame * 7.2, 20) for frame in range(10))
    images = [
        np.broadcast_to((.5 + .5 * np.sin(np.deg2rad(elevation * 12. + phase))).astype(np.float32)
                        [:, None, None], SHAPE)
        for phase, _ in exposures
    ]
    samples = np.concatenate([np.repeat((1. - 2. * sampler.sample(rgb))[None], length, axis=0)
                              for rgb, (_, length) in zip(images, exposures)])
    reference = vs_voltage(*drives(samples, population, StreamingVS.TAU_MS), FIXED_RATIO)
    stream = StreamingVS(rays, population)
    output = np.concatenate([stream.advance(stream.time_ms, rgb, length)
                             for rgb, (_, length) in zip(images, exposures)])
    tolerance = 2e-12
    error = float(np.max(np.abs(output - reference)))
    if error > tolerance or np.max(np.abs(output[160:])) < .1 or np.max(np.abs(output[:160])) > tolerance:
        raise AssertionError("the live detector disagrees with the frozen RGB model")

    split = StreamingVS(rays, population)
    resumed = StreamingVS(rays, population)
    chunks = []
    for j, (rgb, (_, length)) in enumerate(zip(images, exposures)):
        if j == 7:
            chunks.append(split.advance(split.time_ms, rgb, 7))
            resumed.restore(split.checkpoint())
            split = resumed
            length -= 7
        chunks.append(split.advance(split.time_ms, rgb, length))
    if np.concatenate(chunks).tobytes() != output.tobytes() or split.checkpoint() != stream.checkpoint():
        raise AssertionError("restoring in the middle of an exposure changed the voltage history")
    return {"scope": "RGB streaming projected VS; no descending or motor actuation",
            "parent_vs_result_sha256": parent_sha, "detector_identity": stream.identity,
            "duration_ms": stream.time_ms, "split_ms": 287, "bitwise_resume": True,
            "tolerance_mv": tolerance, "max_batch_deviation_mv": error,
            "voltage_range_mv": [float(np.min(output)), float(np.max(output))]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = check(args.bundle, args.parent)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
