"""Package the visual-to-motor closure for a private CPU worker."""

import argparse
import ast
import base64
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "remote_work/kaggle_mdn_recruitment_20261130"
GRAPH_PARENT = "trydotatwo/mukha-public-graph-rebuild-20261120"
PAIRS_PARENT = "trydotatwo/mukha-apl-full-partial-preflight-20261122"
SOURCES = (
    "simplified_flight/descending_point_closure.py",
    "simplified_flight/mdn_recruitment_check.py",
    "remote_work/mdn_annotated_sources_20261130.json",
    "remote_work/hige_order_20261106/male_cns_candidate_bundle_20261122/male_cns_artificial_profile_20261122.py",
)

WORKER = '''
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PAYLOAD = __PACKAGED_FILES__
GRAPH_MARKER_SHA = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"


def only(paths):
    if len(paths) != 1:
        raise ValueError(f"Worker requires exactly one match, found {paths}")
    return paths[0]


def locate(inputs):
    marker = only([path for path in inputs.rglob("public_graph_rebuild_result.json")
                   if "mukha-public-graph-rebuild" in str(path)
                   and hashlib.sha256(path.read_bytes()).hexdigest() == GRAPH_MARKER_SHA])
    graph = only([path.parent for path in marker.parent.rglob("body_ids.npy")])
    pairs = only([path for path in inputs.rglob("selected_pairs.npz")
                  if "mukha-apl-full-partial-preflight" in str(path)])
    return graph, pairs


def run(graph, pairs, output, preflight):
    contents = json.loads(gzip.decompress(base64.b64decode(PAYLOAD, validate=True)))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, payload in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(payload, validate=True))
        projection = root / "remote_work/mdn_annotated_sources_20261130.json"
        command = [sys.executable, "-B", "-m", "simplified_flight.mdn_recruitment_check", "run",
                   str(graph.resolve()), str(pairs.resolve()), str(projection),
                   str(output.resolve())]
        if preflight:
            command.append("--check-layout")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        subprocess.run(command, cwd=root, check=True, timeout=240, env=env)
    if not preflight:
        print("result_sha256", hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--preflight":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path("unused_result.json"), True)
    elif len(sys.argv) == 1:
        graph, pairs = locate(Path("/kaggle/input"))
        run(graph, pairs, Path("/kaggle/working/mdn_recruitment_result.json"), False)
    else:
        raise ValueError("Expected no arguments on Kaggle or --preflight GRAPH PAIRS locally")
'''


def prepare(output):
    contents = {}
    for name in SOURCES:
        raw = (ROOT / name).read_bytes()
        if name.endswith(".py"):
            ast.parse(raw, filename=name)
        else:
            json.loads(raw)
        contents[name] = base64.b64encode(raw).decode("ascii")
    payload = base64.b64encode(gzip.compress(json.dumps(contents).encode("utf-8"), mtime=0))
    worker = WORKER.replace("__PACKAGED_FILES__", repr(payload.decode("ascii")))
    ast.parse(worker)
    metadata = {"id": "trydotatwo/mukha-mdn-recruitment-20261130",
                "title": "Mukha MDN Recruitment 20261130", "code_file": "main.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                "enable_internet": False, "kernel_sources": [GRAPH_PARENT, PAIRS_PARENT],
                "dataset_sources": [], "competition_sources": [], "model_sources": []}
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_bytes(worker.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    prepare(parser.parse_args().output)
