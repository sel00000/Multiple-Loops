"""Select a reusable skill on validation layouts. Never use test feedback in selection."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj

from .episodes import digest, experiment, write_json
from .scene import ROOT, TASKS

STAGES = ("grasp", "lift", "aligned", "seated", "success")
CANDIDATES = ("pocket", "aligned", "guided")


def stage_counts(rows):
    visits = dict.fromkeys(STAGES, 0)
    failures = Counter()
    for row in rows:
        if row["split"] != "val":
            raise ValueError("only validation episodes can update skill selection")
        for k in STAGES:
            if not row["outcome"][k]:
                failures[k] += 1
                break
            visits[k] += 1
    return {"reached": visits, "first_miss": dict(failures)}


def select(reports):
    """Use matched attempts, score complete chains first, break ties in catalogue order."""
    paired, practice = None, {}
    for name in CANDIDATES:
        rows = reports[name]["trials"]
        ids = [(r["index"], r["task"], r["layout"]) for r in rows]
        if (
            not ids
            or len({i[0] for i in ids}) != len(ids)
            or (paired is not None and ids != paired)
        ):
            raise ValueError("unpaired validation layouts")
        paired = ids
        practice[name] = stage_counts(rows)

    def objective(name):
        reached = practice[name]["reached"]
        return reached["success"], sum(reached.values())

    winner = max(CANDIDATES, key=objective)
    misses = practice[winner]["first_miss"]
    return {
        "policy": winner,
        "practice": practice,
        "next_practice": max(misses, key=misses.get) if misses else None,
    }


def fingerprints(root, task):
    ckpt = root / "checkpoints"
    files = (ckpt / f"pocket_{task}.pt", ckpt / "grounded.npz")
    return {p.name: digest(p) for p in files}


def recall(root, task):
    card = json.loads((root / "skills" / f"{task}.json").read_text(encoding="utf8"))
    if (
        card["task"] != task
        or card["policy"] not in CANDIDATES
        or card["split"] != "val"
        or card["mujoco"] != mj.__version__
        or card["weights"] != fingerprints(root, task)
    ):
        raise ValueError("skill is stale or belongs to another fixture")
    return card


def evaluate(root, task, policy, split, n):
    from .policies import load_policy

    args = SimpleNamespace(root=root, task=task, policy=policy, gravity="earth", checkpoint=None)
    actor = None if policy == "expert" else load_policy(args, task)
    return experiment(task, split, n, policy=actor)


def practice(root, task, count):
    from .learning import DEVICE

    weights = fingerprints(root, task)
    # Start with the unmodified diffusion policy. Each change is tested from the
    # full reset, so a correction of insertion can never hide a failed grasp.
    reports = {p: evaluate(root, task, p, "val", count) for p in CANDIDATES}
    selected = select(reports)
    if weights != fingerprints(root, task):
        raise ValueError("checkpoint changed during practice")
    card = dict(
        task=task,
        split="val",
        mujoco=mj.__version__,
        device=DEVICE,
        attempts=count,
        weights=weights,
        **selected,
    )
    write_json(root / "reports" / f"practice_{task}.json", reports)
    write_json(root / "skills" / f"{task}.json", card)
    print("locked", task, card["policy"], flush=True)
    return card


def test(root, task, count, out):
    from .learning import DEVICE

    card = recall(root, task)
    if card["device"] != DEVICE:
        raise ValueError("use the same device as validation")
    policies = list(dict.fromkeys(["expert", "pocket", "guided", card["policy"]]))
    runs = {p: evaluate(root, task, p, "test", count) for p in policies}
    if card != recall(root, task):
        raise ValueError("skill changed during test")
    result = {"selection": card, "results": runs}
    write_json(out / f"table_{task}.json", result)
    print(task, {k: r["summary"]["successes"] for k, r in runs.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("practice", "test", "both"))
    p.add_argument("--root", type=Path, default=Path("runs/table"))
    p.add_argument("--output", type=Path, default=ROOT / "results/campaign")
    p.add_argument("--task", choices=(*TASKS, "all"), default="all")
    p.add_argument("--validation", type=int, default=3)
    p.add_argument("--trials", type=int, default=10)
    args = p.parse_args()
    for name in TASKS if args.task == "all" else (args.task,):
        if args.stage in ("practice", "both"):
            practice(args.root, name, args.validation)
        if args.stage in ("test", "both"):
            test(args.root, name, args.trials, args.output)
