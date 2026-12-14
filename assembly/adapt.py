"""Simulation-only failure adaptation. Select a visual feedback gain on training trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from .autonomous import _plan, evaluate_table, new_log
from .unified_model import DEFAULT, Model, fingerprint
from .unified_train import store

BASE = DEFAULT.parent / "base.npz"
TRAIN = ((31, 0.009), (32, -0.009), (33, 0.012), (34, -0.012))
VAL = ((41, 0.008), (42, -0.008), (43, 0.011), (44, -0.011))
GAINS = (-1.0, -0.5, 0.5, 1.0, 1.5)
DEFAULT_PROMPT = "센서 모듈을 장착해"


def select(rows):
    """Rank bounded candidate actions only by observed binary success, with a tie veto."""
    grouped = {}
    for r in rows:
        if r["split"] != "train" or type(r["success"]) is not bool:
            raise ValueError("training trials required")
        a = grouped.setdefault(r["gain"], {})
        key = (r["index"], r["handle_x"])
        if key in a:
            raise ValueError("duplicate trial")
        a[key] = r["success"]
    if set(grouped) != {0.0, *GAINS} or any(set(a) != set(TRAIN) for a in grouped.values()):
        raise ValueError("incomplete exploration")
    rank = sorted(((sum(rewards.values()), g) for g, rewards in grouped.items()), reverse=True)
    if rank[0][0] <= rank[1][0] or rank[0][0] != len(TRAIN) or not rank[0][1]:
        raise ValueError("no unambiguous improvement")
    return rank[0][1]


def approve(before, after, best):
    def paired(rows):
        return [(r["index"], r["handle_x"]) for r in rows]

    return (
        best in GAINS
        and tuple(paired(before)) == VAL
        and all(r["gain"] == 0.0 for r in before)
        and all(r["gain"] == best for r in after)
        and len(set(paired(before))) == len(before)
        and paired(before) == paired(after)
        and all(r["split"] == "val" and type(r["success"]) is bool for r in before + after)
        and all(r["success"] for r in after)
        and not all(r["success"] for r in before)
    )


def trial(job):
    path, expected, prompt, key, gain, split, (i, x) = job
    model = Model.load(path)
    if model.sha256 != expected:
        raise ValueError("source model changed during adaptation")
    model.a["gain"][model.table.index(key)] = gain
    row = evaluate_table(prompt, (key,), split, i, model=model, handle_x=x)
    obs = next(
        (
            e["regions"][key]
            for e in row["events"]
            if e["type"] == "observe" and key in e["regions"]
        ),
        {},
    )
    return {
        "index": i,
        "handle_x": x,
        "gain": gain,
        "split": split,
        "success": row["success"],
        "reason": row["reason"],
        "steps": row["steps"],
        "measured_offset": obs.get("offset"),
        "trajectory": next(
            (e["trajectory_sha256"] for e in row["events"] if e["type"] == "execute"), None
        ),
    }


def adapt(source, output, prompt=DEFAULT_PROMPT, jobs=4):
    source, output = map(Path, (source, output))
    if output.suffix != ".npz" or not 1 <= jobs <= 16:
        raise ValueError("expected NPZ destination and 1 to 16 workers")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    base = Model.load(source)
    plan = _plan(base, prompt)
    key = plan[0][0]
    if len(plan) != 1 or key not in base.table or base.a["gain"][base.table.index(key)] != 0.0:
        raise ValueError("expected one unadapted table action")
    record = {"parent": base.sha256, "prompt": prompt, "key": key, "promoted": False}
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:

        def batch(split, gains, layouts):
            return list(
                pool.map(
                    trial,
                    [
                        (source, base.sha256, prompt, key, g, split, p)
                        for g in gains
                        for p in layouts
                    ],
                )
            )

        start = record["train"] = batch("train", [0.0], TRAIN)
        if not any(not r["success"] and r["steps"] and r["measured_offset"] for r in start):
            return record | {"reason": "no_observed_failure"}
        start.extend(batch("train", GAINS, TRAIN))
        try:
            best = record["gain"] = select(start)
        except ValueError as exc:
            return record | {"reason": str(exc)}
        before = record["before"] = batch("val", [0.0], VAL)
        after = record["after"] = batch("val", [best], VAL)
        if not approve(before, after, best):
            return record | {"reason": "validation_failed"}
    if fingerprint(source) != base.sha256:
        raise ValueError("training source changed")
    # The base model is immutable. A failed promotion cannot replace any existing revision.
    weights = base.a.copy()
    gains = weights["gain"] = base.a["gain"].copy()
    gains[base.table.index(key)] = best
    revision = base.metadata["revision"] + 1
    meta = base.metadata | {
        "parent": base.sha256,
        "revision": revision,
        "adaptations": base.metadata["adaptations"]
        + [
            {
                "prompt": prompt,
                "key": key,
                "gain": best,
                "train": TRAIN,
                "validation": VAL,
                "successful_validation": len(after),
            }
        ],
    }
    new = store(output, weights, meta, exclusive=True)
    checked = Model.load(output)
    if checked.sha256 != new["sha256"]:
        raise ValueError("new revision not verified")
    return record | {"promoted": True, "sha256": new["sha256"], "reason": "approved"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=BASE)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--log", type=Path)
    a = p.parse_args()
    log = a.log or a.output.with_suffix(".trials.json")
    if log.exists() or log.resolve() in (
        a.output.resolve(),
        a.output.with_suffix(".json").resolve(),
    ):
        p.error("new log destination required")
    r = adapt(a.source, a.output, a.prompt, a.jobs)
    new_log(log, r)
    print(r["reason"], r.get("gain"), r.get("sha256"))
    if not r["promoted"]:
        raise SystemExit(1)
