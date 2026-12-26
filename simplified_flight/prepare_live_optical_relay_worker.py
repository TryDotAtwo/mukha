"""Prepare a private CPU continuation from the frozen loaded-readiness worker."""

import argparse
import ast
import base64
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

import numpy as np

from .descending_optical_projection_check import make_projection
from .live_optical_relay_check import RELAY
from .vs_cockpit_pose_check import accepted_population


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "remote_work/kaggle_signed_flexion_readiness_20261130_v2"
PARENT_SHA = "cee191ac835612eaca84d68e4427b202094e4b7eb8fa5249a17ace51bd8740e4"
DEFAULT_OUTPUT = ROOT / "remote_work/kaggle_live_optical_relay_20261130"
SOURCE = (
    "simplified_flight/live_optical_relay_check.py",
    "simplified_flight/streaming_vs.py",
    "simplified_flight/resident_pitch_check.py",
    "simplified_flight/resident_cpu_observation.py",
)
OPTICAL = ROOT / "remote_work/descending_optical_convergence_20261130"
PACKET = "relay_optical_input.npz"


def optical_packet(parent_files):
    trace = (OPTICAL / "descending_optical_projection_traces.npz").read_bytes()
    metadata = json.loads((OPTICAL / "descending_optical_projection_result.json").read_bytes())
    projection = OPTICAL.with_suffix(".json").read_bytes()
    census = (ROOT / "remote_work/vs_visual_population_20261130.json").read_bytes()
    if (sha256(trace).hexdigest() != metadata["trace_sha256"]
            or sha256(projection).hexdigest() != metadata["projection_sha256"]
            or metadata["analysis_window_ms"] != [100, 300]):
        raise ValueError("Optical calibration differs from the archived experiment")
    with tempfile.TemporaryDirectory() as folder:
        unpacked = Path(folder)
        for name in ("visual_worker.py", "visual_parent/vs_population_receipt.json",
                     "visual_parent/vs_population_result.json"):
            target = unpacked / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, encoded = parent_files[name]
            raw = base64.b64decode(encoded, validate=True)
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Readiness input differs at {name}")
            target.write_bytes(raw)
        _, population, digest = accepted_population(unpacked / "visual_worker.py", unpacked / "visual_parent")
    if digest != metadata["vision_parent_sha256"]:
        raise ValueError("Optical calibration belonged to a different detector")
    order = tuple(metadata["relay_order"])
    col = order.index(RELAY)
    matrices, coverage = make_projection(json.loads(projection), census, population, relay_order=order)
    direct, lpi, opponent = matrices
    with np.load(BytesIO(trace), allow_pickle=False) as archive:
        samples = np.concatenate([archive[key][100:300, :, col] for key in archive.files])
    if not np.isfinite(samples).all() or np.any(samples < 0.) or np.any(samples.max(axis=0) <= 0.):
        raise ValueError("Invalid direct/opponent optical calibration")
    selected = {key: metadata[key] for key in ("trace_sha256", "projection_sha256", "vision_parent_sha256")}
    selected.update(relay_body=RELAY, direct_contacts=[coverage["direct_supported_contacts"][col],
                                                      coverage["direct_total_contacts"][col]])
    packet = BytesIO()
    np.savez_compressed(packet, direct=direct[col], lpi=lpi, opponent=opponent[col],
                        peaks=samples.max(axis=0), metadata=json.dumps(selected))
    return packet.getvalue()


def prepare(output):
    template = (PARENT / "main.py").read_bytes()
    if sha256(template).hexdigest() != PARENT_SHA:
        raise ValueError("The loaded readiness launcher differs from its pinned bytes")
    source = template.decode("utf-8")
    assignment = next(item for item in ast.parse(source).body
                      if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
                      and item.targets[0].id == "P")
    encoded = next(item.value for item in ast.walk(assignment) if isinstance(item, ast.Constant))
    payload = json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))
    del payload["files"]["archived_margin_traces.npz"]
    for filename in SOURCE:
        raw = (ROOT / filename).read_bytes()
        payload["files"][filename] = [sha256(raw).hexdigest(), base64.b64encode(raw).decode("ascii")]
    raw = optical_packet(payload["files"])
    payload["files"][PACKET] = [sha256(raw).hexdigest(), base64.b64encode(raw).decode("ascii")]
    for old, new in (
        ('"archive-trace": root / "archived_margin_traces.npz"', f'"optical-input": root / "{PACKET}"'),
        ("simplified_flight.resident_signed_flexion_readiness", "simplified_flight.live_optical_relay_check"),
        ("signed_flexion_readiness_result.json", "live_optical_relay_result.json"),
        ("signed_flexion_readiness_worker.json", "live_optical_relay_worker.json"),
        ("signed_flexion_readiness_worker_failure.log", "live_optical_relay_worker_failure.log"),
        ("env=env, timeout=900, check=True", "env=env, timeout=1200, check=True"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Loaded readiness launcher changed at {old}")
        source = source.replace(old, new)
    compressed = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    source = source.replace(encoded, base64.b64encode(compressed).decode("ascii"), 1)
    ast.parse(source)
    metadata = json.loads((PARENT / "kernel-metadata.json").read_bytes())
    metadata.update(id="trydotatwo/mukha-live-optical-relay-20261130", title="Mukha Live Optical Relay 20261130")
    if not metadata["is_private"] or metadata["enable_gpu"] or metadata["enable_tpu"]:
        raise ValueError("The run requires the existing private CPU scope")
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(sha256(source.encode("utf-8")).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    prepare(parser.parse_args().output)
