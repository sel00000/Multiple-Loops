"""Run a camera-guided task on the single V-mounted A0912 pair in Earth gravity."""

import argparse
import json
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import vision_camera as camera
from .cube_rebuild import Rejected
from .earth_task import native, wait_until
from .episodes import write_json
from .transfer_bench import variant
from .transfer_cases import CASES, DECK, EDGE, world
from .transfer_plan import HOLD, SHELF, blockers, physical, plan
from .vision_buttons import ButtonBench, route
from .vision_buttons import solve as press
from .vision_motion import Leg, MotionBench, solve
from .vision_recovery import recover
from .vision_rig import PITCH_DEG


def serial(rig, observe, goal):
    """Control group. Same V frame and RGB-D observations, prior sequential routing."""
    if rig.puzzle:
        from .transfer_cases import solve_puzzle

        keys = solve_puzzle(observe(rig)["bits"], goal["bits"])
        for side in range(2):
            for k in route(keys, side, rig.park[side]):
                rig.press_pair({side: k})
            rig.stow((side,))
        if observe(rig)["bits"] != goal["bits"]:
            raise Rejected("board_mismatch")
        return
    for _ in range(5 * len(goal) + 1):
        pos = observe(rig)
        action, _ = plan(pos, goal)
        if action is None:
            return
        key, dst = action
        src = pos[key]
        height = max(0.350, max([p[2] for p in pos.values()] + [dst[2]]) + 0.138)
        cutoff = 0.072 if height <= 0.39 else 0.026
        via = None
        if min(src[1], dst[1]) < -cutoff and max(src[1], dst[1]) > cutoff:
            choices = [p for p in SHELF[:2] if not blockers(pos, key, p, 0.004)]
            if not choices:
                raise Rejected("no_handoff")
            via = min(
                choices, key=lambda b: np.linalg.norm(b - src) + np.linalg.norm(b - dst)
            )
        for drop in [via, dst] if via is not None else [dst]:
            side = int(src[1] + drop[1] > 0)
            rig.stow((1 - side,))
            rig.run_pair([Leg(key, side, src, drop, dst, height)], pos)
            if drop is via:
                pos = observe(rig)
                src = pos[key]
    raise Rejected("move_budget")


def as_list(data):
    return {k: np.asarray(v).tolist() for k, v in data.items()}


def comparison(estimate, truth):
    """Scoring only. Never pass an error or the simulator pose to the policy."""
    if set(estimate) != set(truth):
        return {"complete": False}
    if "bits" in truth:
        return {
            "complete": True,
            "incorrect": int(
                np.count_nonzero(np.asarray(estimate["bits"]) != truth["bits"])
            ),
        }
    errors = np.array([np.subtract(estimate[k], truth[k]) for k in truth]) * 1000
    return {
        "complete": True,
        "count": len(truth),
        "max_mm": float(np.max(np.linalg.norm(errors, axis=1))),
        "mean_mm": float(np.mean(np.linalg.norm(errors, axis=1))),
    }


def goal_slots(case, goal):
    if "bits" in goal:
        return {"bits": list(goal["bits"])}
    return {
        k: (
            float(p[1] / EDGE),
            float((p[0] - 0.60) / EDGE),
            round(float((p[2] - DECK) / EDGE - 0.5)),
        )
        for k, p in goal.items()
    }


def run(
    case,
    seed=0,
    *,
    mode="nominal",
    record=False,
    reference=None,
    hook=None,
    photos=None,
):
    """Sense, execute, then score with a separate physical verifier."""
    case = variant(case, seed)
    target_frames = (
        camera.load_frames(reference) if reference else camera.goal_frames(case)
    )
    goal = camera.estimate(target_frames)
    if reference:
        if not case.scored or case.category == "recovery":
            raise ValueError("custom reference is for a scored cube or puzzle task")
        if set(goal) != set(case.start):
            raise ValueError("reference and scene have different objects")
        case = replace(case, goal=goal_slots(case, goal))
    scans = []
    snapshots = []
    budget = {}
    if photos is not None:
        photos.mkdir(parents=True, exist_ok=True)
        camera.save_frames(photos / "reference.npz", target_frames)

    def observe(rig):
        frames = camera.capture(rig)
        seen = camera.estimate(frames)
        if set(seen) != set(goal):
            raise Rejected("missing_detection")
        if not scans and photos is not None:
            camera.save_frames(photos / "start.npz", frames)
        scans.append({"time": float(rig.data.time), "seen": as_list(seen)})
        # Save ground truth for post-run error computation. Never use it for planning.
        snapshots.append({"bits": rig.bits.tolist()} if rig.puzzle else rig.positions())
        return seen

    def watch(sim):
        if abs(sim.data.time - 120) < 1e-6:
            budget.update(physical(sim))
        if hook:
            hook(sim)

    if case.category == "recovery":
        centre = mode in ("centre", "both")
        blocked = mode in ("blocked", "both") or (mode == "perturb" and seed == 7405)
        rig, result = recover(
            case,
            seed=seed,
            centre=centre,
            blocked=blocked,
            observe=observe,
            goal=goal,
            record=record,
            hook=watch,
        )
    else:
        cls = ButtonBench if case.category == "buttons" else MotionBench
        rig = cls(case, seed=seed, record=record)
        rig.controller = watch
        needed = 24 if rig.puzzle else len(case.goal)
        history = []
        reason = "success"
        try:
            if mode == "serial":
                serial(rig, observe, goal)
                for i in range(2):
                    rig.stow((i,))
            elif rig.puzzle:
                press(rig, observe, goal, seed)
            else:
                solve(rig, observe, goal)
            rig.mode = "verify"
            for j in range(HOLD + 1):
                if j:
                    rig.tick()
                score = physical(rig)
                if rig.attached() or rig.held is not None:
                    raise Rejected("still_attached")
                if min(rig.data.xpos[rig.heads, 2]) < 0.34:
                    raise Rejected("hands_not_clear")
                if not score.get("up", True):
                    raise Rejected("switch_stuck")
                history.append(score["matched"])
            if case.scored and min(history) != needed:
                raise Rejected("not_stable")
            if not case.scored:
                reason = "exploration" if rig.puzzle else "paths"
        except Rejected as exc:
            reason = str(exc)
        result = {
            "code": case.code,
            "seed": seed,
            "scored": case.scored,
            "success": reason == "success" if case.scored else None,
            "reason": reason,
            "collision": rig.fault,
            "state": physical(rig),
            "needed": needed,
            "history": history,
            "time_s": float(rig.data.time),
            "phase": rig.mode,
            "moves": rig.moves,
            "rounds": rig.rounds,
            "presses": rig.presses,
            "events": [],
            "disturbances": [],
            "keys": [e["key"] for e in rig.presses],
            "parallel_ticks": rig.parallel_ticks,
            "dual_hold_ticks": rig.dual_hold_ticks,
            "handoffs": rig.handoffs,
            "detached": not bool(rig.attached()),
            "start": as_list(rig.initial),
            "bits0": case.start.get("bits", []),
        }
    if photos is not None:
        camera.save_frames(photos / "end.npz", camera.capture(rig))
    for frame, actual in zip(scans, snapshots, strict=True):
        frame["error"] = comparison(frame["seen"], actual)
    truth = case.goal if rig.puzzle else {k: world(v) for k, v in case.goal.items()}
    result.update(
        rig="A0912_V",
        grippers=["Robotiq 2F-85"] * 2,
        pitch_deg=PITCH_DEG,
        mode=mode,
        goal=as_list(goal),
        scans=scans,
        reference="external" if reference else "rendered",
        goal_error=None if reference else comparison(goal, truth),
        check_3000=budget,
        elapsed_s=round(float(rig.data.time), 2),
    )
    return rig, result


def viewer(stack, speed):
    window = None
    start = last = 0

    def show(rig):
        nonlocal window, start, last
        if window is None:
            window = stack.enter_context(native(rig.model, rig.data))
            with window.lock():
                window.cam.lookat[:] = [0.40, 0, 0.545]
                window.cam.azimuth, window.cam.elevation, window.cam.distance = (
                    177,
                    -16,
                    2.96,
                )
            start = time.monotonic()
        if window.is_running():
            wait_until(window, start + rig.data.time / speed)
            now = time.monotonic()
            if now - last >= 0.025 or rig.mode == "verify":
                window.sync()
                last = now

    return show


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        nargs="?",
        default="27",
        type=lambda s: s.upper().zfill(2),
        choices=CASES,
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--scenario",
        choices=("normal", "centre", "blocked", "both"),
        default="normal",
        help="08 disturbance",
    )
    p.add_argument("--reference", type=Path, help="calibrated RGB-D target NPZ")
    p.add_argument(
        "--captures", type=Path, help="export reference, first and last RGB-D frames"
    )
    p.add_argument("--view", action="store_true")
    p.add_argument("--speed", type=float, default=4)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.seed < 0 or not np.isfinite(args.speed) or args.speed <= 0:
        p.error("use a non-negative seed and positive finite speed")
    if args.scenario != "normal" and args.task != "08":
        p.error("use 08 for disturbance experiments")
    mode = (
        args.scenario
        if args.scenario != "normal"
        else "perturb"
        if args.seed
        else "nominal"
    )
    with ExitStack() as stack:
        hook = viewer(stack, args.speed) if args.view else None
        _, r = run(
            CASES[args.task],
            args.seed,
            mode=mode,
            reference=args.reference,
            photos=args.captures,
            hook=hook,
        )
    if args.output:
        write_json(args.output, r)
    summary = {
        k: r[k]
        for k in ("rig", "code", "mode", "reason", "success", "elapsed_s", "handoffs")
    }
    summary.update(
        parallel_s=round(r["parallel_ticks"] / 25, 2),
        views=len(r["scans"]),
        moves=len(r["moves"]),
        presses=len(r["presses"]),
    )
    if r["scored"]:
        summary.update(matched=r["state"]["matched"], needed=r["needed"])
    print(json.dumps(summary, indent=2))
    if r["success"] is False or (
        not r["scored"] and r["reason"] not in ("paths", "exploration")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
