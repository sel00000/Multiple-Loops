"""Run one instruction against a chosen MuJoCo fixture, with no device services."""

import time
from contextlib import nullcontext

from .control import Arm
from .episodes import DEFAULT_STEPS, metadata, rollout, write_json
from .opendm import authorize
from .policies import load_policy
from .sensors import Camera


def decide(args, rgb):
    if getattr(args, "fixed_task", False):
        if args.prompt.strip():
            raise ValueError("fixed task mode does not interpret instructions")
        return {"allowed": True, "reason": "fixed_task_demo"}
    if not args.prompt.strip():
        if args.policy == "act":
            return {"allowed": True, "reason": "explicit_act"}
        return {"allowed": False, "reason": "no_instruction"}
    if args.url:
        allowed, reason = authorize(args.prompt, rgb, args.task, args.url, args.review_url)
        return {"allowed": allowed, "reason": reason, "backend": "loopback"}
    from .dm05 import local_model

    readout = None
    if args.intent == "adapted":
        readout = args.root / "checkpoints/dm05_intent.npz"
        if not readout.is_file():
            raise FileNotFoundError(
                f"missing {readout}, run python -m assembly.dm05_intent --root {args.root}"
            )
    result = local_model().decide(args.prompt, rgb, args.task, readout)
    if result["allowed"] and args.review_url:
        allowed, reason = authorize(args.prompt, rgb, args.task, args.review_url)
        result.update(allowed=allowed, reason=reason, review=True)
    return result


def operate(args):
    arm = Arm(args.task, gravity=args.gravity)
    arm.reset(args.split, args.index)
    camera = Camera(arm)
    run_id = str(time.time_ns())
    decision = None
    try:
        meta = metadata(arm, args.split, args.index, args.policy, camera)
        meta.update(steps=0, outcome={"success": False, "reason": "no_instruction"})
        try:
            decision = decide(args, camera.read(0.0).rgb)
            label = decision.get("predicted") or decision.get("label") or decision["reason"]
            print(f"작업 판단 {label} | {decision['reason']}", flush=True)
            if decision["allowed"]:
                policy = load_policy(args, args.task)
                steps = getattr(policy, "info", {}).get("steps", DEFAULT_STEPS)
                if args.steps is not None:
                    if args.steps < 1:
                        raise ValueError("--steps must be positive")
                    steps = min(steps, args.steps)
                tags = None
                if getattr(args, "apriltag", False):
                    from .apriltag import acquire, check

                    tags, *_ = acquire(arm)
                    check(tags, pair=False)
                viewer = nullcontext()
                if not args.headless:
                    from .earth_task import native

                    viewer = native(arm.model, arm.data)
                with viewer as window:
                    if window:
                        window.opt.geomgroup[3:5] = 0
                        window.cam.lookat[:] = [0.55, 0, 0.22]
                        window.cam.distance, window.cam.azimuth, window.cam.elevation = (
                            1.25,
                            140,
                            -30,
                        )
                    meta = rollout(
                        arm,
                        args.split,
                        args.index,
                        camera,
                        policy,
                        steps=steps,
                        viewer=window,
                        tags=tags,
                    )
            else:
                meta["outcome"]["reason"] = decision["reason"]
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            meta["outcome"] = {"success": False, "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        camera.close()
    meta.update(request=args.prompt, decision=decision, requested_policy=args.policy)
    path = args.root / "sessions" / f"{run_id}.json"
    write_json(path, meta)
    print(f"실행 {meta['steps']}틱 | 결과 {meta['outcome']['reason']} | 기록 {path}", flush=True)
    return meta
