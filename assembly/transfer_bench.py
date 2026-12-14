"""Run all reconstructed targets with frozen motion profiles, plus held-out starts."""

import argparse
import csv
import json
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from .earth_learning import read, require, signatures
from .episodes import digest, write_json
from .scene import ROOT
from .transfer_cases import CASES
from .transfer_plan import probe, trial
from .transfer_rig import CHECKPOINT

RUN = ROOT / "runs/task_transfer"
RESULT = ROOT / "results/task_transfer"
TEST = (7401, 7402, 7403, 7404, 7405)
TRACE = ("seconds", "qpos", "buttons", "phase", "arm", "target", "held")
BUDGET = 3000


def variant(case, seed):
    if seed and case.category == "buttons":
        rng = np.random.default_rng([seed, int(case.code)])
        return replace(case, start={"bits": rng.integers(0, 2, 24).tolist()})
    return case


def manifest():
    old = read(ROOT / "results/earth_dual/manifest.json")["source"]
    require(signatures() == old, "changed arm model or trainer")
    require(
        digest(CHECKPOINT) == read(ROOT / "results/earth_dual/summary.json")["model"],
        "checkpoint changed",
    )
    items = [
        "assembly/" + n + ".py"
        for n in ("transfer_cases", "transfer_plan", "transfer_rig", "transfer_bench")
    ]
    videos = sorted((ROOT / "paper/task").glob("*.mp4"))
    require([p.name[:2] for p in videos] == list(CASES), "unmatched footage")
    return {
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "checkpoint": digest(CHECKPOINT),
        "old": old,
        "source": {f: digest(ROOT / f) for f in items},
        "seeds": list(TEST),
        "videos": {f.name: digest(f) for f in videos},
    }


def jobs():
    yield from ((c, 0, "nominal") for c in CASES)
    yield "08", 0, "centre_push"
    for seed in TEST:
        yield from ((c, seed, "perturb") for c, case in CASES.items() if case.scored)


def name(code, seed, mode):
    return code + "_" + (str(seed) if mode == "perturb" else mode)


def one(base, code, seed, mode):
    case = variant(CASES[code], seed)
    path = base / (name(code, seed, mode) + ".json")
    record = mode == "nominal"
    if not path.exists():
        frozen = probe(case) if record else None
        rig, r = trial(
            case, seed, record, push_height=0.04 if mode == "centre_push" else 0.010
        )
        r["probe"] = frozen
        r["mode"] = mode
        if record:
            target = path.with_suffix(".npz")
            np.savez_compressed(
                target,
                **{
                    k: np.asarray(v)
                    for k, v in zip(TRACE, zip(*rig.samples, strict=True), strict=True)
                },
            )
            r["trace"] = digest(target)
        write_json(path.with_suffix(".tmp"), r)
        path.with_suffix(".tmp").replace(path)
    r = read(path)
    require((r["code"], r["seed"], r["mode"]) == (code, seed, mode), "wrong condition")
    if record:
        require(r["trace"] == digest(path.with_suffix(".npz")), "trace mismatch")
    return r


def stats(rows):
    return {
        "n": len(rows),
        "ok": sum(r["success"] is True for r in rows),
        "by_120s": sum(
            r["success"] is True and r["time_s"] <= 120.000001 for r in rows
        ),
        "reasons": dict(Counter(r["reason"] for r in rows)),
    }


def summarize(rows):
    allrows = [r for r in rows if r["scored"]]
    return {
        "nominal": stats([r for r in allrows if r["mode"] == "nominal"]),
        "perturb": stats([r for r in allrows if r["mode"] == "perturb"]),
        "by_task": {
            c: stats([r for r in rows if r["mode"] == "perturb" and r["code"] == c])
            for c, x in CASES.items()
            if x.scored
        },
        "centre_push": stats([r for r in rows if r["mode"] == "centre_push"]),
    }


def export(base, rows):
    write_json(base / "summary.json", summarize(rows))
    with (base / "trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "task",
                "condition",
                "seed",
                "success",
                "reason",
                "score",
                "total",
                "seconds",
                "moves",
                "presses",
                "matched_at_3000",
                "finished_by_3000",
                "shift_mm",
            ]
        )
        for r in rows:
            k = r["code"]
            score = r["state"]["matched"]
            w.writerow(
                [
                    k,
                    CASES[k].title,
                    r["mode"],
                    r["seed"],
                    r["success"],
                    r["reason"],
                    score if r["scored"] else "",
                    r["needed"] if r["scored"] else "",
                    round(r["time_s"], 3),
                    len(r["moves"]),
                    len(r["presses"]),
                    r["check_3000"].get("matched", score) if r["scored"] else "",
                    bool(r["success"] and r["time_s"] <= 120.000001)
                    if r["scored"]
                    else "",
                    (r["disturbance"] or {}).get("shift_mm", ""),
                ]
            )


def evaluate(base, workers):
    base.mkdir(exist_ok=True, parents=True)
    spec = manifest()
    meta = base / "manifest.json"
    if meta.exists():
        require(spec == read(meta), "use a new run folder")
    else:
        require(not list(base.glob("*.json")), "no provenance")
        write_json(meta, spec)
    write_json(base / "cases.json", {c: asdict(x) for c, x in CASES.items()})
    todo = list(jobs())
    done = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        first = {pool.submit(one, base, *j): j for j in todo}
        for future in as_completed(first):
            job = first[future]
            r = future.result()
            done[job] = r
            print(
                len(done),
                *job,
                r["reason"],
                r["state"]["matched"],
                round(r["time_s"], 2),
                flush=True,
            )
    require(manifest() == spec, "source changed")
    export(base, [done[k] for k in todo])
    print(json.dumps(read(base / "summary.json")["perturb"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUN)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    evaluate(args.out, args.jobs)
