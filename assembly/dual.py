"""Two-arm assembly evaluation. Left transfers the load while right holds a free receiver."""

import argparse
from pathlib import Path

import numpy as np

from .carrier import SUPPORT, Carrier, rotation_z, smooth
from .control import DOWN, expert
from .episodes import Score, write_json
from .orbit_policy import ReleaseProfile
from .policies import load_policy
from .scene import DT, TASKS
from .sensors import Camera, Projection


def brace(sim, goal, grip):
    return np.r_[sim.ik(goal, rotation_z(np.pi) @ DOWN, side=1), grip]


def grasp_receiver(sim, target, camera, record=None):
    support = np.r_[target, 0.12] + SUPPORT
    src = sim.data.site("arm2_pinch").xpos.copy()
    for i in range(35):
        p = src + (support - src) * smooth((i + 1) / 19)
        sim.step([sim.commands[0], brace(sim, p, 0.73 * smooth((i - 20) / 8))])
        if record:
            record(sim, "support", camera.read(0.0))
    if not sim.bilateral(1, "B"):
        raise ValueError("receiver_missed")
    return support


def support_command(sim, support, k, press_mm=0.58, follow_mm=1.15):
    # Preload after grasp, then follow part of the 1U unloading stroke before release.
    follow = follow_mm * 0.001 if sim.name == "satellite_join" else 0.0
    release = smooth((k - 66) / 3)
    pressure = press_mm * 0.001 * smooth((k - 48) / 8) * (1 - release) + follow * release
    return brace(sim, support + [0, 0, pressure], 0.73)


def assemble(
    sim,
    camera,
    index,
    policy=None,
    profile=None,
    record=None,
    split="test",
    press_mm=0.58,
    follow_mm=0.85,
):
    sim.reset(index, split)
    score = Score(sim)
    # Estimated XY from the two fixed-color optical marks. Nominal service plane Z is known.
    obs = camera.read(0.0)
    source, target = Projection(camera.calibration).anchors(obs.rgb, obs.depth)
    held = 0
    abort = None
    try:
        support = grasp_receiver(sim, target, camera, record)
        if policy:
            policy.reset(camera.calibration, index)
        else:
            sim.solver.start, sim.solver.goal = np.r_[source, 0.12], np.r_[target, 0.12]
            path = expert(sim.solver)
        for k in range(89):
            obs = camera.read(k * DT) if policy or record else None
            if policy:
                _, action = policy.command(sim, obs)
                if profile:
                    action = profile.apply(sim, policy, obs, action)
            else:
                _, cmd = next(path)
                action = np.r_[sim.ik(sim.solver.scratch.site("pinch").xpos.copy()), cmd[6]]
            sim.step([action, support_command(sim, support, k, press_mm, follow_mm)])
            score.update(sim)
            held += int(sim.bilateral(1, "B"))
            if record:
                record(sim, "assemble", camera.read((k + 1) * DT))
    except ValueError as e:
        abort = str(e)
    if not score.trace:
        score.update(sim)
    metrics = sim.bus_metrics()
    if not abort and (sim.unexpected or metrics["warnings"]):
        abort = "unplanned_contact_or_warning"
    if not abort and held != 89:
        abort = "lost_receiver"
    return {
        "task": sim.name,
        "split": split,
        "index": index,
        "receiver_held_ticks": held,
        "follow_mm": follow_mm if sim.name == "satellite_join" else 0.0,
        "retention_n": sim.retention_n,
        "consecutive_deck_samples": score.contact_steps,
        "carrier": metrics,
        "outcome": score.result(abort),
        "policy": policy.provenance if policy else "rgbd_ik",
        "release_profile": profile.sha if profile else None,
        **(
            {"live_refined_ticks": len(policy.refined_ticks)}
            if hasattr(policy, "refined_ticks")
            else {}
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/orbit/zero_g"))
    p.add_argument("--task", choices=[*TASKS, "all"], default="all")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--start", type=int, default=40)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--policy", choices=("expert", "aligned", "live"), default="expert")
    p.set_defaults(gravity="zero")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--release-profile", action="store_true")
    p.add_argument("--no-stabilize", action="store_true")
    p.add_argument("--press-mm", type=float, default=0.58)
    p.add_argument(
        "--follow-mm", type=float, default=1.15, help="Receiver unloading stroke for 1U transfer"
    )
    p.add_argument(
        "--retention-n", type=float, default=0.0, help="Optional contact-triggered normal load"
    )
    p.add_argument("--out", type=Path, default=Path("runs/orbit/dual.json"))
    args = p.parse_args()
    if args.policy == "expert" and args.release_profile:
        p.error("select --policy aligned or live when using a learned release profile")
    if args.policy == "live" and (not args.checkpoint or args.task == "all"):
        p.error("--policy live requires a single --task and a --checkpoint")
    rows = []
    for task in TASKS if args.task == "all" else [args.task]:
        sim = Carrier(task, stabilize=not args.no_stabilize, retention_n=args.retention_n)
        camera = Camera(sim)
        policy = load_policy(args, task) if args.policy != "expert" else None
        profile = (
            ReleaseProfile(args.root, task)
            if args.release_profile and args.policy == "aligned"
            else None
        )
        try:
            for index in range(args.start, args.start + args.trials):
                try:
                    trial = assemble(
                        sim,
                        camera,
                        index,
                        policy,
                        profile,
                        split=args.split,
                        press_mm=args.press_mm,
                        follow_mm=args.follow_mm,
                    )
                except ValueError as exc:
                    trial = {
                        "task": task,
                        "index": index,
                        "split": args.split,
                        "outcome": {"success": False, "reason": str(exc)},
                    }
                rows.append(trial)
                out = trial["outcome"]
                print(
                    task,
                    index,
                    out["reason"],
                    round(out.get("xy_mm", 0), 3),
                    round(out.get("z_mm", 0), 3),
                    trial.get("carrier", {}).get("unexpected_contacts", []),
                    flush=True,
                )
                write_json(args.out, rows)
        finally:
            camera.close()


if __name__ == "__main__":
    main()
