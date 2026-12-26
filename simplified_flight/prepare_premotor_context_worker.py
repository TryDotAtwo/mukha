"""Package a private CPU continuation of the proven visual-motion worker."""

import argparse
import ast
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "remote_work/kaggle_resident_visual_motion_20261130"
DEFAULT_OUT = ROOT / "remote_work/kaggle_premotor_matched_background_20261130"
SLUG = "trydotatwo/mukha-premotor-matched-background-20261130"
OLD_SHA = "7606909cb44d443b3d424f4d535184f1dedd035c7a3ccb3471bcfb158a643d74"
NEW_FILES = (
    "cockpit.py", "resident_pitch_check.py", "resident_cpu_observation.py",
    "premotor_phase_check.py", "resident_premotor_context_check.py",
)


def prepare(output):
    old = (OLD / "main.py").read_bytes()
    if sha256(old).hexdigest() != OLD_SHA:
        raise ValueError("unexpected template worker")
    source = old.decode("utf-8")
    assign = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.Assign) and node.targets[0].id == "P")
    packed = next(node.value for node in ast.walk(assign) if isinstance(node, ast.Constant))
    payload = json.loads(gzip.decompress(base64.b64decode(packed, validate=True)))
    for filename in NEW_FILES:
        relative = "simplified_flight/" + filename
        contents = (ROOT / relative).read_bytes()
        ast.parse(contents, filename=relative)
        payload["files"][relative] = [sha256(contents).hexdigest(), base64.b64encode(contents).decode("ascii")]
    updated = base64.b64encode(gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)).decode("ascii")
    source = source.replace(packed, updated, 1)
    for previous, current in (
        ("simplified_flight.resident_visual_motion_check", "simplified_flight.resident_premotor_context_check"),
        ("visual_motion_result.json", "premotor_context_result.json"),
        ("visual_motion_worker.json", "premotor_context_worker.json"),
        ("visual_motion_worker_failure.log", "premotor_context_worker_failure.log"),
    ):
        if source.count(previous) != 1:
            raise ValueError(f"template reference differs for {previous}")
        source = source.replace(previous, current)
    ast.parse(source)
    meta = json.loads((OLD / "kernel-metadata.json").read_bytes())
    meta.update(id=SLUG, title="Mukha Premotor Matched Background 20261130")
    if not meta["is_private"] or meta["enable_gpu"] or meta["enable_tpu"]:
        raise ValueError("expected private CPU metadata")
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(sha256((output / "main.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    prepare(parser.parse_args().output)
