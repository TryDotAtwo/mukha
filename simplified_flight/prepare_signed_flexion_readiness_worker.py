"""Package the signed flexion observation on the completed right-motor worker's exact inputs."""

import argparse
import ast
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "remote_work/kaggle_right_motor_margin_20261130"
OLD_SHA = "8d451023ee8a79c4218ea523b43afb4c820baa032fdb858a209ef44f09676e57"
ARCHIVE = ROOT / "remote_work/kaggle_right_motor_margin_20261130_v1_output/right_motor_margin_traces.npz"
MODULE = "simplified_flight/resident_signed_flexion_readiness.py"
DEFAULT_OUT = ROOT / "remote_work/kaggle_signed_flexion_readiness_20261130"
SLUG = "trydotatwo/mukha-signed-flexion-readiness-20261130"


def prepare(output):
    template = (OLD / "main.py").read_bytes()
    source = template.decode("utf-8")
    if sha256(template).hexdigest() != OLD_SHA:
        raise ValueError("The right-motor worker differs from its pinned bytes")
    assignment = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id == "P")
    packed = next(node.value for node in ast.walk(assignment) if isinstance(node, ast.Constant))
    payload = json.loads(gzip.decompress(base64.b64decode(packed, validate=True)))
    archive = ARCHIVE.read_bytes()
    prior = json.loads((ARCHIVE.parent / "right_motor_margin_result.json").read_bytes())
    if sha256(archive).hexdigest() != prior["trace_sha256"]:
        raise ValueError("The archived combined trace must be the original NPZ")
    module = (ROOT / MODULE).read_bytes()
    ast.parse(module)
    for relative, data in ((MODULE, module), ("archived_margin_traces.npz", archive)):
        payload["files"][relative] = [sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")]
    compressed = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    source = source.replace(packed, base64.b64encode(compressed).decode("ascii"), 1)
    for old, new in (
        ('"apl-native-library": library, "output": output}',
         '"apl-native-library": library, "archive-trace": root / "archived_margin_traces.npz", "output": output}'),
        ("simplified_flight.resident_right_motor_margin_check", "simplified_flight.resident_signed_flexion_readiness"),
        ('subprocess.run([*actual, "--record"],', "subprocess.run(actual,"),
        ("right_motor_margin_result.json", "signed_flexion_readiness_result.json"),
        ("right_motor_margin_worker.json", "signed_flexion_readiness_worker.json"),
        ("right_motor_margin_worker_failure.log", "signed_flexion_readiness_worker_failure.log"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Missing or ambiguous template usage: {old}")
        source = source.replace(old, new)
    ast.parse(source)
    metadata = json.loads((OLD / "kernel-metadata.json").read_bytes())
    metadata.update(id=SLUG, title="Mukha Signed Flexion Readiness 20261130")
    if not metadata["is_private"] or metadata["enable_gpu"] or metadata["enable_tpu"]:
        raise ValueError("Expected private CPU metadata")
    output.mkdir(parents=True, exist_ok=True)
    worker = source.encode("utf-8")
    (output / "main.py").write_bytes(worker)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{sha256(worker).hexdigest()} {len(worker)} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    prepare(parser.parse_args().output)
