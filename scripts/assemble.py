"""Single entry point. No active object attachment or tag-based localization."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from assembly.autonomous import KITS, _log, _plan, new_log, run, viewer
from assembly.unified_model import Model
from assembly.workcell import PARTS
from scripts.goal_assembly import GOAL, objective


def execute(prompt, *, index=0, parts=None, reference=None, hook=None, dm05=False):
    model = Model.load()
    report = _log(model, prompt, index)
    try:
        if not 0 <= index < 100000:
            raise ValueError("invalid index")
        if parts is not None and not (
            isinstance(parts, (tuple, list))
            and 1 <= len(parts) <= 3
            and all(isinstance(k, str) and k in PARTS for k in parts)
            and len(set(parts)) == len(parts)
        ):
            raise ValueError("invalid workcell")
        if GOAL.fullmatch("".join(prompt.split())):
            if dm05 or reference:
                raise ValueError("incompatible goal options")
            return objective(prompt, parts or KITS[0], index, hook=hook)
        plan = _plan(model, prompt)
        key = plan[0][0]
        if not key.startswith("case:"):
            return run(prompt, index=index, parts=parts, dm05=dm05, hook=hook, reference=reference)
        if parts is not None or dm05:
            raise ValueError("pattern requires the V workcell")
        from scripts.friction import evaluate

        result = evaluate(prompt, index, hook=hook, reference=reference)
        if result["model_sha256"] != model.sha256 or key != "case:" + result["code"]:
            raise RuntimeError("pattern or model changed during execution")
        report.update(
            plan=[key],
            rig="A0912_V",
            success=result["success"],
            reason=result["reason"],
            steps=round(result["seconds"] / 0.04),
            scores={key: result},
            events=result.get("moves", []),
        )
    except ValueError as exc:
        report["reason"] = str(exc)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--world", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--view", action="store_true")
    p.add_argument("--speed", type=float, default=1.5)
    p.add_argument("--out", type=Path)
    p.add_argument("--dm05", action="store_true")
    a = p.parse_args()
    if not 0.1 <= a.speed <= 10 or (a.out and a.out.exists()):
        p.error("expected a new log path and speed between 0.1 and 10")
    parts = json.loads(a.world.read_bytes()) if a.world else None
    if a.world and not isinstance(parts, list):
        p.error("expected a JSON array of parts")
    with ExitStack() as stack:
        ans = execute(
            a.prompt,
            index=a.index,
            parts=parts,
            reference=a.reference,
            hook=viewer(stack, a.speed) if a.view else None,
            dm05=a.dm05,
        )
    if a.out:
        new_log(a.out, ans)
    print(
        json.dumps(
            {k: v for k, v in ans.items() if k not in ("events", "scores")},
            ensure_ascii=False,
            indent=2,
        )
    )
    if ans["success"] is False or (
        ans["success"] is None and ans["reason"] not in ("paths", "exploration")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
