"""Commands for the simplified flight test stand."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path


def diagnostic(args):
    import mujoco

    from .diagnostic import DiagnosticPilot
    from .mission import Mission, TARGETS
    from .plant import RocketPlant

    reports = {}
    for label, target, enabled, gimbal, perturb in (
        ("left", "left", True, True, True),
        ("right", "right", True, True, True),
        ("no_gimbal", "left", True, False, False),
        ("zero", "left", False, False, False),
    ):
        plant = RocketPlant(args.dt)
        initial = plant.state()
        mission = Mission(initial, TARGETS[target], plant.dt)
        pilot = DiagnosticPilot(initial, TARGETS[target], gimbal=gimbal, disturbance=perturb)
        replay = None
        compared_ticks = 0
        while not mission.complete:
            state = plant.state()
            command = pilot(state) if enabled else (0.0,) * 4
            if label == "left" and replay is None and state.time >= 29.0:
                replay = RocketPlant(args.dt)
                replay.restore(json.loads(json.dumps(plant.snapshot(), allow_nan=False)))
            state = plant.step(*command)
            if replay is not None:
                compared = replay.step(*command)
                if compared != state:
                    raise RuntimeError(f"plant restore diverged at tick {state.tick}")
                compared_ticks += 1
            mission.record(state)
        report = asdict(mission.result())
        report["compared_restore_ticks"] = compared_ticks
        reports[label] = report

    passed = (
        reports["left"]["success"] and reports["right"]["success"]
        and reports["left"]["compared_restore_ticks"] > 0
        and reports["no_gimbal"]["failure"] == "off_pad_impact"
        and reports["zero"]["failure"] == "no_liftoff"
    )
    output = {
        "mode": "diagnostic_state_feedback",
        "dt_s": args.dt, "mujoco": mujoco.__version__,
        "checks_passed": passed, "cases": reports,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    print(json.dumps(output, indent=2, allow_nan=False), flush=True)
    return 0 if passed else 1


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    command = sub.add_parser("diagnostic", help="test six-axis physics against an isolated pilot")
    command.add_argument("--dt", type=float, default=0.005)
    command.add_argument("--output", type=Path)
    command.set_defaults(run=diagnostic)
    return cli


def main():
    args = parser().parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
