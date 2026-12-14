"""Test every three-part kit without part names and three external RGB-D targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

from assembly.autonomous import new_log, plain, run
from assembly.autonomy_eval import isolated
from assembly.mission import held_out
from assembly.scene import ROOT
from assembly.transfer_cases import CASES, piles, world
from assembly.unified_model import DEFAULT, fingerprint
from assembly.workcell import PARTS
from scripts.goal_assembly import objective

PROMPT = "작업대의 부품 세 개를 모두 조립해 줘"
TARGETS = [
    piles((-2.3, -1.55, "R"), (2.3, -1.55, "O"), (-2.3, 1.55, "G"), (2.3, 1.55, "B")),
    piles((-2.0, -1.0, "R"), (1.0, -2.1, "O"), (-1.0, 2.1, "G"), (2.0, 1.0, "B")),
    piles((-2.4, 0, "RG"), (2.4, 0, "OB")),
]


def kits(job):
    isolated()
    index, inventory = job
    report = objective(PROMPT, inventory, index)
    if report["success"] and (
        len(report["plan"]) != 3
        or set(inventory) != set(report["plan"])
        or min(
            report["scores"][k].get("retained_ticks", 0) - s
            for k, s in zip(report["plan"], (214, 107, 0), strict=True)
        )
        < 0
    ):
        raise ValueError("incomplete compound success")
    return {"inventory": list(inventory), "result": report}


def reference(j, folder):
    from copy import copy

    from assembly.transfer_plan import physical
    from assembly.vision_camera import close_cameras, goal_frames, save_frames

    goal = TARGETS[j]
    if any(c.goal == goal for c in CASES.values()):
        raise ValueError("target already in catalogue")
    target = replace(CASES["01"], goal=goal)
    path = folder / f"reference_{j}.npz"
    save_frames(path, goal_frames(target))
    close_cameras()
    # Recheck with the exact original design after the rollout. This checks
    # against errors in the policy's estimate of the reference as well.
    seen = []

    def capture(rig):
        if not seen:
            seen.append(rig)

    row = run(held_out()["case:01"], index=6190 + j, reference=path, hook=capture)
    truth = {}
    if seen:
        scorer = copy(seen[0])
        scorer.case = target
        truth = physical(scorer)
    return plain(
        {
            "target": {k: world(v) for k, v in goal.items()},
            "result": row,
            "geometry": truth,
            "file": path.name,
            "sha256": fingerprint(path),
            "passed": row["success"] and truth.get("matched") == 4,
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/autonomy/novel")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    isolated()
    a.out.mkdir(parents=True, exist_ok=False)
    combos = list(enumerate(combinations(PARTS, 3), start=8570))
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(kits, combos))
    tests = [reference(i, a.out) for i in range(len(TARGETS))]
    isolated()
    totals = {
        "kits": sum(r["result"]["success"] for r in rows),
        "n": len(rows),
        "reference": sum(r["passed"] for r in tests),
        "m": len(tests),
    }
    new_log(
        a.out / "report.json",
        {
            "model_sha256": fingerprint(DEFAULT),
            "planner": fingerprint(ROOT / "scripts/goal_assembly.py"),
            "evaluator": fingerprint(Path(__file__)),
            "kits": rows,
            "references": tests,
            "totals": totals,
        },
    )
    print(totals)


if __name__ == "__main__":
    main()
