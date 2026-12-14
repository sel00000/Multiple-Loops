"""Local Korean instruction -> bounded, observed MuJoCo execution. Simulation only."""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .control import HOME
from .mission import parse
from .unified_model import DEFAULT, Model
from .workcell import Workcell

KITS = (
    ("satellite_join", "panel_mount", "part_fit"),
    ("pick_place", "module_dock", "peg_in_hole"),
    ("sensor_insert", "panel_mount", "peg_in_hole"),
)


def native_value(o):
    if isinstance(o, (np.ndarray, np.generic)):
        return o.tolist()
    raise TypeError(type(o).__name__)


def plain(data):
    return json.loads(json.dumps(data, allow_nan=False, default=native_value))


def _plan(model, prompt):
    parsed = parse(prompt)
    if len(parsed) > 3:
        raise ValueError("too_many_steps")
    plan = []
    for guard, clause in parsed:
        key, score, gap = model.propose(clause)
        if key != guard:
            raise ValueError("language_disagreement")
        if score < 0.07 or gap < 0.012:
            raise ValueError("uncertain_intent")
        # The grammar can veto a proposal, never repair it or substitute another skill.
        plan.append((key, clause))
    return plan


def _log(model, prompt, index):
    return {
        "requested": prompt,
        "index": index,
        "plan": [],
        "steps": 0,
        "events": [],
        "scores": {},
        "model_sha256": model.sha256,
        "success": False,
        "reason": "not_started",
    }


def _bind(model, key, clause, seen):
    first = model.executive(clause, seen)
    if first["key"] != key or first["action"] != "approach":
        raise ValueError("no_pending_action")
    second = model.command(clause, seen, HOME)
    if second["key"] != key:
        raise ValueError("motor_disagreement")
    return first, second


def _execute(cell, path, report, hook):
    arm = cell.arm
    # Return to the same calibrated observation pose without resetting physics.
    tail = np.linspace(path[-1, :3], HOME, 19)[1:]
    q = arm.state[:6]
    commands = []
    for pose in np.vstack([path, np.c_[tail, np.zeros(len(tail))]]):
        new = arm.ik(pose[:3], seed=q)
        if np.max(abs(new - q)) > 0.32:
            raise ValueError("unsafe_step")
        commands.append(np.r_[new, pose[3]])
        q = new
    for action in commands:
        cell.step(action)
        report["steps"] += 1
        if hook:
            hook(arm)


def _observe(cell, log):
    rgb, seen = cell.observe()
    log.append(
        {
            "type": "observe",
            "time_s": round(float(cell.arm.data.time), 3),
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "regions": seen,
        }
    )
    return rgb, seen


def _table(model, plan, cell, report, hook, dm05):
    log = report["events"]
    rgb, seen = _observe(cell, log)
    # Validate *all* references against the same real camera capture before moving.
    for key, clause in plan:
        _bind(model, key, clause, seen)
        if dm05:
            from .mission_dm import review
            from .scene import ROOT

            answer = review(key, clause, rgb, ROOT / "runs/table")
            log.append(dict(type="dm05", **answer))
            if not answer["allowed"]:
                raise ValueError("dm05_" + answer["reason"])

    finished = []
    for key, clause in plan:
        for attempt in (1, 2):
            high, low = _bind(model, key, clause, seen)
            path = low.pop("trajectory")
            log.append(
                {
                    "type": "execute",
                    "clause": clause,
                    "attempt": attempt,
                    "executive": high,
                    "motor": low,
                    "trajectory_sha256": hashlib.sha256(path.tobytes()).hexdigest(),
                }
            )
            if attempt == 1:
                cell.begin(key)
            _execute(cell, path, report, hook)
            rgb, seen = _observe(cell, log)
            for prev, text in finished:
                if prev not in seen or model.executive(text, seen)["action"] != "advance":
                    raise ValueError("previous_placement_lost")
            if key not in seen:
                raise ValueError("lost_visual_contact")
            if model.executive(clause, seen)["action"] == "advance":
                finished.append((key, clause))
                log.append({"type": "verified", "key": key})
                break
            # Replan only if the part is still upright on the source side.
            if attempt >= 2 or seen[key]["source"][1] >= -0.055:
                raise ValueError("placement_failed")
            log.append({"type": "retry", "key": key})
    report["reason"] = "completed"


def evaluate_table(
    prompt,
    parts,
    split,
    index,
    *,
    layout=None,
    handle_x=0.009,
    path=DEFAULT,
    model=None,
    dm05=False,
    hook=None,
):
    """The evaluator constructs the world. Neither its inventory nor coordinates enter the policy."""
    model = Model.load(path) if model is None else model
    report = _log(model, prompt, index)
    report.update(rig="A0912_table", split=split)
    cell = None
    try:
        plan = _plan(model, prompt)
        report["plan"] = [k for k, _ in plan]
        if any(k not in model.table for k, _ in plan):
            raise ValueError("requires_different_rig")
        cell = Workcell(tuple(parts), split, index, layout=layout, handle_x=handle_x)
        _table(model, plan, cell, report, hook, dm05)
    except ValueError as exc:
        report["reason"] = str(exc)
    finally:
        if cell is not None:
            cell.close()
    # Independent post-episode physical judgement. Never used in the action loop.
    if cell is not None:
        scores = report["scores"] = cell.results()
        issue = next((s["reason"] for s in scores.values() if not s["success"]), None)
        if report["reason"] == "completed" and set(scores) == set(report["plan"]) and not issue:
            report.update(success=True, reason="success")
        elif issue:
            report.update(stop=report["reason"], reason=issue)
    return plain(report)


def _pair(model, clause, index, report, hook):
    from .fit_camera import close, render
    from .fit_env import InsertionBench
    from .fit_rollout import execute
    from .vision_rig import using_curves

    if index in model.metadata["pair_train_seeds"]:
        raise ValueError("pair_training_seed")
    with using_curves(model.curves()):
        rig = InsertionBench(index, coupler_margin=0.0005)
        try:
            rgb = render(rig)
            actions = model.dual(clause, rgb, rig.state())
        finally:
            close()
        score, trace = execute(rig, actions, hook=hook)
        report.update(
            rig="A0912_V",
            success=score["success"],
            reason=score["reason"],
            steps=score["step"] + 1 if "step" in score else len(trace.get("action", [])),
            scores={"pair": score},
        )
        report["events"].append(
            {
                "type": "dual",
                "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                "coupler_margin": 0.0005,
            }
        )


def _case(model, key, index, report, hook, reference):
    from .transfer_cases import CASES
    from .vision_rig import using_curves
    from .vision_task import run as solve

    code = key.split(":")[1]
    mode = "both" if code == "08" else ("perturb" if index else "nominal")
    with using_curves(model.curves()):
        rig, r = solve(CASES[code], index, mode=mode, hook=hook, reference=reference)
    stats = {
        "code": code,
        "mode": mode,
        "scored": r["scored"],
        "success": r["success"],
        "reason": r["reason"],
        "matched": r["state"].get("matched"),
        "needed": r.get("needed"),
        "elapsed_s": r["elapsed_s"],
        "moves": len(r["moves"]),
        "presses": len(r["presses"]),
        "check_120s": r["check_3000"],
        "detached": r["detached"],
        "observations": len(r["scans"]),
        "reference": r["reference"],
    }
    report.update(
        rig="A0912_V",
        success=r["success"],
        reason=r["reason"],
        scores={key: stats},
        steps=round(float(rig.data.time) / 0.04),
        events=r.get("events", []),
    )


def run(prompt, *, index=0, path=DEFAULT, parts=None, dm05=False, hook=None, reference=None):
    model = Model.load(path)
    report = _log(model, prompt, index)
    try:
        plan = _plan(model, prompt)
        keys = report["plan"] = [k for k, _ in plan]
        key, clause = plan[0]
        if not 0 <= index < 100000:
            raise ValueError("index_out_of_range")
        if reference and not key.startswith("case:"):
            raise ValueError("reference_requires_pattern")
        if parts is not None or key in model.table:
            # Convenience demo loader only. Benchmark inventory is fixed by its caller.
            if parts is None:
                parts = next((kit for kit in KITS if set(keys) <= set(kit)), tuple(sorted(keys)))
            return evaluate_table(prompt, parts, "test", index, model=model, dm05=dm05, hook=hook)
        if dm05:
            raise ValueError("unsupported_dm05_skill")
        if key == "pair":
            _pair(model, clause, index, report, hook)
        else:
            _case(model, key, index, report, hook, reference)
    except ValueError as exc:
        report["reason"] = str(exc)
    return plain(report)


def viewer(stack, speed):
    from .earth_task import native, wait_until

    window = None

    def show(rig):
        nonlocal window, start
        if window is None:
            window = stack.enter_context(native(rig.model, rig.data))
            with window.lock():
                single = rig.model.nu == 7
                window.cam.lookat[:] = [0.48, 0, 0.30] if single else [0.40, 0, 0.545]
                window.cam.azimuth, window.cam.elevation, window.cam.distance = (
                    (150, -34, 2.14) if single else (177, -19, 2.95)
                )
            start = time.monotonic() - rig.data.time / speed
        if not window.is_running():
            raise ValueError("closed_viewer")
        wait_until(window, start + rig.data.time / speed)
        window.sync()

    start = 0
    return show


def new_log(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument(
        "--dm05", action="store_true", help="require local OpenDM approval of each table clause"
    )
    p.add_argument(
        "--world",
        type=Path,
        help="JSON array of one to three physical parts, for an independent table fixture",
    )
    p.add_argument("--reference", type=Path, help="new RGB-D target for a compatible arrangement")
    p.add_argument("--view", action="store_true")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not 0.1 <= args.speed <= 10:
        p.error("expected speed between 0.1 and 10")
    parts = json.loads(args.world.read_text(encoding="utf-8")) if args.world else None
    if args.world and not (
        isinstance(parts, list)
        and 1 <= len(parts) <= 3
        and all(isinstance(k, str) for k in parts)
        and len(set(parts)) == len(parts)
    ):
        p.error("invalid workcell inventory")
    if args.out and args.out.exists():
        p.error("new output path required")
    with ExitStack() as stack:
        hook = viewer(stack, args.speed) if args.view else None
        r = run(
            args.prompt,
            index=args.index,
            path=args.model,
            parts=parts,
            dm05=args.dm05,
            hook=hook,
            reference=args.reference,
        )
    if args.out:
        new_log(args.out, r)
    print(json.dumps({k: v for k, v in r.items() if k != "events"}, ensure_ascii=False, indent=2))
    if r["success"] is False or (
        r["success"] is None and r["reason"] not in ("exploration", "paths")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
