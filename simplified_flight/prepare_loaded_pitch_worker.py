"""Package the preloaded pitch and lesson wiring checks on a private CPU worker."""

import argparse
import ast
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .prepare_premotor_context_worker import OLD, OLD_SHA, ROOT


DEFAULT_OUT = ROOT / "remote_work/kaggle_loaded_pitch_20261130"
SLUG = "trydotatwo/mukha-loaded-pitch-cpu-20261130"
FILES = (
    "cockpit.py", "embodied.py", "resident_pilot.py", "resident_pitch_check.py",
    "resident_cpu_observation.py", "resident_visual_motion.py", "loaded_pitch_visual_check.py",
    "live_optical_lesson_smoke.py", "flight_reinforcement.py", "lesson_runtime.py",
    "learning_gate.py", "pitch_contact_force_check.py", "right_pitch_train_check.py",
    "right_pitch_pulse_check.py",
)


def prepare(output):
    raw = (OLD / "main.py").read_bytes()
    if sha256(raw).hexdigest() != OLD_SHA:
        raise ValueError("unexpected template worker")
    source = raw.decode("utf-8")
    assign = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.Assign) and node.targets[0].id == "P")
    packed = next(node.value for node in ast.walk(assign) if isinstance(node, ast.Constant))
    payload = json.loads(gzip.decompress(base64.b64decode(packed, validate=True)))
    for name in FILES:
        relative = "simplified_flight/" + name
        data = (ROOT / relative).read_bytes()
        ast.parse(data, filename=relative)
        payload["files"][relative] = [sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")]
    archive = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    source = source.replace(packed, base64.b64encode(archive).decode("ascii"), 1)
    for old, new in (
        ("simplified_flight.resident_visual_motion_check", "simplified_flight.loaded_pitch_visual_check"),
        ("visual_motion_result.json", "loaded_pitch_result.json"),
        ("visual_motion_worker.json", "loaded_pitch_worker.json"),
        ("visual_motion_worker_failure.log", "loaded_pitch_worker_failure.log"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"unexpected template reference: {old}")
        source = source.replace(old, new)
    ast.parse(source)
    metadata = json.loads((OLD / "kernel-metadata.json").read_bytes())
    metadata.update(id=SLUG, title="Mukha Loaded Pitch CPU 20261130")
    if not metadata["is_private"] or metadata["enable_gpu"] or metadata["enable_tpu"]:
        raise ValueError("expected private CPU metadata")
    output.mkdir(parents=True, exist_ok=True)
    worker = source.encode("utf-8")
    (output / "main.py").write_bytes(worker)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(sha256(worker).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    prepare(parser.parse_args().output)
