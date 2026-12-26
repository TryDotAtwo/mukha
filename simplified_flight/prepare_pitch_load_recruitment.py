"""Build the private CPU worker using the pinned graph and loaded-pitch result."""
import argparse
import ast
import base64
import gzip
import json
from pathlib import Path

from .prepare_mdn_recruitment_worker import GRAPH_PARENT, PAIRS_PARENT, ROOT, WORKER


SLUG = "trydotatwo/mukha-load-recruitment-20261130"
PITCH_PARENT = "trydotatwo/mukha-loaded-pitch-cpu-20261130"
MAPPING_PARENT = "trydotatwo/mukha-apl-full-graph-cutover-20261121"
PROJECTION = "remote_work/pitch_load_annotation_20261130.json"
SOURCES = (
    PROJECTION,
    "simplified_flight/pitch_load_recruitment.py",
    "simplified_flight/premotor_phase_check.py",
    "simplified_flight/descending_point_closure.py",
    "remote_work/hige_order_20261106/male_cns_candidate_bundle_20261122/male_cns_artificial_profile_20261122.py",
)


COMMAND = '''
def run(graph, pairs, mapping, result, traces, output, preflight):
    contents = json.loads(gzip.decompress(base64.b64decode(PAYLOAD, validate=True)))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, payload in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(payload, validate=True))
        projection = root / "remote_work/pitch_load_annotation_20261130.json"
        command = [sys.executable, "-B", "-m", "simplified_flight.pitch_load_recruitment", "run"]
        for name, path in zip(("graph", "pairs", "mapping", "result", "traces", "projection", "output"),
                              (graph, pairs, mapping, result, traces, projection, output), strict=True):
            command += [f"--{name}", str(path.resolve())]
        if preflight:
            command.append("--check-layout")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        subprocess.run(command, cwd=root, check=True, timeout=240, env=env)
    if not preflight:
        print("result_sha256", hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--preflight":
        run(*(Path(value) for value in sys.argv[2:]), Path("unused_result.json"), True)
    elif len(sys.argv) == 1:
        inputs = Path("/kaggle/input")
        graph, pairs = locate(inputs)
        mapping = only([path for path in inputs.rglob("apl_full_graph_cutover_mapping.npz")
                        if "mukha-apl-full-graph-cutover" in str(path)])
        result = only([path for path in inputs.rglob("loaded_pitch_result.json")
                       if "mukha-loaded-pitch-cpu" in str(path)])
        run(graph, pairs, mapping, result, result.with_name("loaded_pitch_traces.npz"),
            Path("/kaggle/working/pitch_load_recruitment.json"), False)
    else:
        raise ValueError("Expected no arguments on Kaggle or --preflight GRAPH PAIRS MAPPING RESULT TRACES locally")
'''


def prepare(output):
    files = {}
    for name in SOURCES:
        raw = (ROOT / name).read_bytes()
        if name.endswith(".py"):
            ast.parse(raw, filename=name)
        else:
            json.loads(raw)
        files[name] = base64.b64encode(raw).decode("ascii")
    cargo = base64.b64encode(gzip.compress(json.dumps(files).encode("utf-8"), mtime=0)).decode("ascii")
    source = (WORKER[:WORKER.index("\ndef run(")] + "\n" + COMMAND).replace("__PACKAGED_FILES__", repr(cargo))
    ast.parse(source)
    metadata = {"id": SLUG, "title": "Mukha Load Recruitment 20261130", "code_file": "main.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
                "kernel_sources": [GRAPH_PARENT, PAIRS_PARENT, MAPPING_PARENT, PITCH_PARENT],
                "dataset_sources": [], "competition_sources": [], "model_sources": []}
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)

