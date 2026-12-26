"""Package the contact-sustained vision assay for the same private CPU backend."""
import argparse
import ast
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .prepare_loaded_pitch_worker import DEFAULT_OUT as TEMPLATE, ROOT


SLUG = "trydotatwo/mukha-passive-pitch-cpu-20261130"
EXPECTED_TEMPLATE = "f58c91a0213e3475d42ae0ef17884d51c3a5cb3524fd0568f9a91741983d9d2f"


def prepare(output, *, active_cpg=False, left_cpg=False, right_motor_margin=False):
    raw = (TEMPLATE / "main.py").read_bytes()
    if sha256(raw).hexdigest() != EXPECTED_TEMPLATE:
        raise ValueError("unexpected loaded-pitch worker")
    source = raw.decode("utf-8")
    assignment = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.Assign) and node.targets[0].id == "P")
    packed = next(node.value for node in ast.walk(assignment) if isinstance(node, ast.Constant))
    payload = json.loads(gzip.decompress(base64.b64decode(packed, validate=True)))
    names = ["simplified_flight/" + name for name in
             ("cockpit.py", "resident_passive_pitch_check.py", "passive_pitch_contact_check.py")]
    if active_cpg or left_cpg or right_motor_margin:
        names += ["simplified_flight/resident_cpg_context_check.py", "remote_work/pitch_cpg_spiking_v2_20261130.json"]
    if left_cpg:
        names += ["simplified_flight/" + part for part in
                  ("resident_left_cpg_check.py", "resident_throttle_replay_check.py", "resident_visual_motion.py")]
    if right_motor_margin:
        names += ["simplified_flight/" + part for part in
                  ("resident_right_motor_margin_check.py", "loaded_pitch_visual_check.py", "capture.py")]
    for relative in names:
        data = (ROOT / relative).read_bytes()
        if relative.endswith(".py"):
            ast.parse(data, filename=relative)
        else:
            json.loads(data)
        payload["files"][relative] = [sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")]
    cargo = base64.b64encode(gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)).decode("ascii")
    source = source.replace(packed, cargo, 1)
    if right_motor_margin:
        name, module = "right_motor_margin", "resident_right_motor_margin_check"
    elif left_cpg:
        name, module = "left_cpg", "resident_left_cpg_check"
    elif active_cpg:
        name, module = "cpg_context", "resident_cpg_context_check"
    else:
        name, module = "passive_pitch", "resident_passive_pitch_check"
    replacements = [("simplified_flight.loaded_pitch_visual_check", "simplified_flight." + module)]
    replacements += [(f"loaded_pitch_{tail}", f"{name}_{tail}")
                     for tail in ("result.json", "worker.json", "worker_failure.log")]
    if right_motor_margin:
        replacements.append(("subprocess.run(actual,", 'subprocess.run([*actual, "--record"],'))
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"unexpected template reference: {old}")
        source = source.replace(old, new)
    ast.parse(source)
    metadata = json.loads((TEMPLATE / "kernel-metadata.json").read_bytes())
    if right_motor_margin:
        metadata.update(id="trydotatwo/mukha-right-motor-margin-20261130", title="Mukha Right Motor Margin 20261130")
    elif left_cpg:
        metadata.update(id="trydotatwo/mukha-left-cpg-cpu-20261130", title="Mukha Left CPG CPU 20261130")
    elif active_cpg:
        metadata.update(id="trydotatwo/mukha-cpg-context-cpu-20261130", title="Mukha CPG Context CPU 20261130")
    else:
        metadata.update(id=SLUG, title="Mukha Passive Pitch CPU 20261130")
    if not metadata["is_private"] or metadata["enable_gpu"] or metadata["enable_tpu"]:
        raise ValueError("expected private CPU metadata")
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--active-cpg", action="store_true")
    modes.add_argument("--left-cpg", action="store_true")
    modes.add_argument("--right-motor-margin", action="store_true")
    args = parser.parse_args()
    prepare(args.output, active_cpg=args.active_cpg, left_cpg=args.left_cpg,
            right_motor_margin=args.right_motor_margin)

