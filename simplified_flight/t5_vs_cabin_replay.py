"""Measure isolated graded T5–LPi–VS effects with archived full MaleCNS inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .t5_vs_opponency import (DT_MS, GRAPH_ID, LPI_TO_VS, REST_MV, T5C_TO_LPI, T5D_TO_VS,
                              T5VsOpponency, engineering_check)


def summary(directory, schema, id_key, arms, ticks, directions):
    receipt = (directory / "result.json").read_bytes()
    meta = json.loads(receipt)
    path = directory / "traces.npz"
    trace_sha = sha256(path.read_bytes()).hexdigest()
    if (meta["schema"] != schema or meta["graph_sha256"] != GRAPH_ID or meta["dt_ms"] != DT_MS
            or meta["traces_sha256"] != trace_sha or meta["engineering_pass"] is not True
            or meta["induction"] is not False):
        raise ValueError(f"incompatible archived T5 run at {directory}")
    ids = meta[id_key]
    indices = [ids.index(pair[0]) for pair in (T5C_TO_LPI, T5D_TO_VS)]
    metrics, vs = {}, {}
    with np.load(path, allow_pickle=False) as traces:
        for arm in arms:
            voltage = traces[f"{arm}_point_voltage"]
            if voltage.shape != (ticks, len(ids)) or voltage.dtype != np.float64 or not np.isfinite(voltage).all():
                raise ValueError(f"incompatible T5 inputs for arm {arm}")
            t5 = voltage[:, indices]
            intact, cut = T5VsOpponency(), T5VsOpponency()
            predicted = np.array([intact.advance(c, d) for c, d in t5]) - REST_MV
            no_lpi = np.array([cut.advance(c, d, lpi_to_vs=False)[1] for c, d in t5]) - REST_MV
            vs[arm] = predicted[:, 1], no_lpi
            metrics[arm] = {
                "t5_peak_abs_mv": np.abs(t5 - REST_MV).max(axis=0).tolist(),
                "lpi_peak_abs_mv": float(np.abs(predicted[:, 0]).max()),
                "vs_min_max_mv": [float(predicted[:, 1].min()), float(predicted[:, 1].max())],
                "lpi_to_vs_cut_peak_abs_effect_mv": float(np.abs(predicted[:, 1] - no_lpi).max()),
            }
    contrast = np.subtract(*[vs[arm] for arm in directions])
    return {"input_receipt_sha256": sha256(receipt).hexdigest(), "input_trace_sha256": trace_sha,
            "frames_of_neural_state_per_arm": ticks, "arms": metrics, "direction_contrast_arms": directions,
            "vs_peak_abs_direction_contrast_intact_and_lpi_cut_mv": np.abs(contrast).max(axis=1).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("live", "period", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    engineering_check()
    result = {
        "scope": "isolated graded replay of recorded T5 voltages; open loop, no fitted conductances",
        "graph_sha256": GRAPH_ID, "pairs": (T5D_TO_VS, T5C_TO_LPI, LPI_TO_VS), "dt_ms": DT_MS,
        "live_80ms": summary(args.live, "mukha.live-native-t5-pitch.v1", "monitor_body_ids_in_order",
                             ("forward", "reverse", "forward_cut", "reverse_cut"), 800, ("forward", "reverse")),
        "period_1000ms": summary(args.period, "mukha.t5-native-excitation.v1", "monitor_order",
                                 ("up", "down", "still"), 10000, ("up", "down")),
        "sources_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                           for name in ("t5_vs_cabin_replay.py", "t5_vs_opponency.py", "lamina_ort.py")},
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: sample["vs_peak_abs_direction_contrast_intact_and_lpi_cut_mv"]
                      for key, sample in result.items() if key in ("live_80ms", "period_1000ms")}))


if __name__ == "__main__":
    main()
