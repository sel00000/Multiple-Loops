"""Run from the project root using python -m assembly.lab."""

import argparse
from pathlib import Path

from .episodes import experiment, write_json
from .scene import GRAVITIES, TASKS, run_root


def main():
    parser = argparse.ArgumentParser(description="A0912 satellite assembly in MuJoCo")
    commands = parser.add_subparsers(dest="cmd", required=True)
    publish = commands.add_parser(
        "lerobot", help="Build and verify LeRobot v3 from expert recordings"
    )
    publish.add_argument("--root", type=Path)
    publish.add_argument(
        "--verify", action="store_true", help="Only check the existing LeRobot dataset"
    )
    publish.add_argument("--gravity", choices=GRAVITIES, default="earth")
    for cmd in ["collect", "eval", "train", "export", "operate", "send", "language", "live"]:
        p = commands.add_parser(cmd)
        if cmd == "send":
            p.add_argument("packets", type=Path)
            p.add_argument("--port", type=int, default=8765)
            continue
        p.add_argument(
            "--task",
            choices=list(TASKS) + (["all"] if cmd in ["collect", "eval", "export"] else []),
            default="peg_in_hole",
        )
        p.add_argument("--gravity", choices=GRAVITIES, default="earth")
        p.add_argument(
            "--root", type=Path, help="Base directory. Zero gravity uses its zero_g/ subdirectory."
        )
        if cmd in ("operate", "language"):
            p.add_argument(
                "--apriltag",
                action="store_true",
                help="Locate both fixtures from tag36h11 and registered depth",
            )
        if cmd == "language":
            p.add_argument(
                "--fixed-task",
                action="store_true",
                help="Demonstrate the selected skill without a language model",
            )
        if cmd == "collect":
            p.add_argument(
                "--raw-only", action="store_true", help="Defer publication for batch collection"
            )
        if cmd == "live":
            p.add_argument("--operator", choices=["umi", "scripted"], default="umi")
            p.add_argument("--episodes", type=int, default=14)
            p.add_argument("--start", type=int, default=0)
            p.add_argument(
                "--steps", type=int, help="Tick limit per episode (UMI 600, scripted 89)"
            )
            p.add_argument(
                "--autonorm", type=int, default=2, help="Successful demos to fix statistics"
            )
            p.add_argument(
                "--demos", type=int, help="Scripted demos before policy (default autonorm + 2)"
            )
            p.add_argument(
                "--takeover-at", type=int, help="Scripted takeover tick in first policy episode"
            )
            p.add_argument("--fast", action="store_true", help="Unpaced scripted simulation")
            p.add_argument(
                "--dual", action="store_true", help="Use the zero-g carrier with right-arm support"
            )
            p.add_argument("--device", choices=["cpu", "cuda"])
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--seed", type=int, default=7)
            p.add_argument("--headless", action="store_true")
        if cmd in ["eval", "collect"]:
            p.add_argument("--trials", type=int, default=5)
            p.add_argument("--start", type=int, default=0)
        if cmd in ["live", "eval"]:
            p.add_argument(
                "--release-profile",
                action="store_true",
                help="Enable live zero-g contact refinement",
            )
        if cmd in ["eval", "operate", "language"]:
            policies = [
                "pocket",
                "aligned",
                "act",
                "opendm",
                "live",
                "grounded",
                "guided",
                "validated",
            ]
            if cmd == "eval":
                policies.append("profiled")
            p.add_argument(
                "--policy",
                choices={"eval": ["expert"], "operate": ["manual"], "language": []}[cmd] + policies,
                default={"eval": "expert", "operate": "manual", "language": "guided"}[cmd],
            )
            p.add_argument(
                "--url", help="Optional loopback OpenDM server instead of local inference"
            )
            p.add_argument(
                "--checkpoint", type=Path, help="Checkpoint file or directory of task checkpoints"
            )
        if cmd in ["eval", "language"]:
            p.add_argument("--split", choices=["val", "test"], default="val")
        if cmd in ("language", "operate"):
            p.add_argument("--intent", choices=["adapted", "base"], default="adapted")
        if cmd in ["train", "export"]:
            p.add_argument("--source", choices=["expert", "human"], default="expert")
        if cmd == "train":
            p.add_argument("--policy", choices=["pocket", "act"], default="pocket")
            p.add_argument("--updates", type=int, default=3000)
            p.add_argument("--init-checkpoint", type=Path, help="Fine-tune an existing task policy")
            p.add_argument("--lr", type=float, default=None)
            p.add_argument("--batch", type=int, default=32)
            p.add_argument("--seed", type=int, default=7)
        if cmd in ["operate", "language"]:
            p.add_argument("--index", type=int, default=0)
            p.add_argument("--prompt", default="")
            p.add_argument("--review-url")
            p.add_argument("--steps", type=int, default=600 if cmd == "operate" else None)
            p.add_argument("--headless", action="store_true")
        if cmd in ["operate", "live"]:
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if getattr(args, "apriltag", False) and (
        args.gravity != "earth"
        or args.policy not in ("guided", "grounded", "pocket", "aligned", "act", "validated")
    ):
        parser.error("--apriltag requires a fixed-table fixture-relative policy")
    if getattr(args, "fixed_task", False) and args.prompt.strip():
        parser.error("--fixed-task requires an empty prompt")
    if args.cmd == "send":
        from .remote import send

        return send(args.packets, args.port)
    if getattr(args, "policy", None) == "live" and (not args.checkpoint or args.task == "all"):
        parser.error("--policy live requires a single --task and a --checkpoint")
    if getattr(args, "release_profile", False) and (
        args.gravity != "zero" or getattr(args, "policy", "live") != "live"
    ):
        parser.error("--release-profile requires live imitation with --gravity zero")
    args.root = run_root(args.root, args.gravity)
    print(f"gravity={args.gravity} {GRAVITIES[args.gravity]} m/s²  root={args.root}", flush=True)
    if args.cmd == "lerobot":
        from .lerobot_data import publish_dataset

        return publish_dataset(args.root, args.gravity, verify_only=args.verify)
    if args.cmd == "live":
        from .live import run

        return run(args)
    if args.cmd == "operate":
        from .remote import operate

        return operate(args)
    if args.cmd == "language":
        from .operate import operate

        result = operate(args)
        if not result["outcome"]["success"]:
            raise SystemExit(1)
        return
    if args.cmd == "train":
        from .learning import train

        return train(args)
    if args.cmd == "export":
        from .opendm import export

        return export(args.root, args.task, args.source, args.gravity)
    collecting = args.cmd == "collect"
    split = "train" if collecting else args.split
    label = "expert" if collecting else args.policy
    if args.task == "all" and getattr(args, "checkpoint", None) and not args.checkpoint.is_dir():
        parser.error("one checkpoint can only be evaluated on its own task")
    results = {}
    for task in TASKS if args.task == "all" else [args.task]:
        policy = None
        if label != "expert":
            from .policies import load_policy

            policy = load_policy(args, task)
        results[task] = experiment(
            task,
            split,
            args.trials,
            args.root if collecting else None,
            policy,
            start=args.start,
            gravity=args.gravity,
        )
        print(task, results[task]["summary"], flush=True)
    if getattr(args, "release_profile", False):
        label += "_profile"
    report = f"{label}_{args.task}_{split}_{args.start}_{args.trials}.json"
    write_json(args.root / "reports" / report, results)
    if collecting and not args.raw_only:
        from .lerobot_data import publish_dataset

        publish_dataset(args.root, args.gravity)


if __name__ == "__main__":
    main()
