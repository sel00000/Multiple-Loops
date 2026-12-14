"""Train the V pair on the pinned LeRobot split and run new physics trials and video tasks."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj

from .episodes import digest, write_json
from .fit_env import FOLDER
from .fit_eval import fit_checked, interval, one
from .fit_rollout import TEST, TRAIN
from .scene import ROOT
from .transfer_cases import CASES
from .transfer_rig import CHECKPOINT


def catalog(folder):
    files = sorted(folder.glob("*.mp4"))
    by_id = {f.name.split("_", 1)[0]: f for f in files}
    if len(by_id) != len(files) or set(by_id) != set(CASES):
        raise ValueError(f"task catalogue mismatch in {folder}: {set(by_id) ^ set(CASES)}")
    return by_id


def video_trial(job):
    from .vision_task import run

    code, seed = job
    case = CASES[code]
    mode = "both" if code == "08" else ("perturb" if seed else "nominal")
    _, result = run(case, seed, mode=mode)
    return {
        "code": code,
        "title": case.title,
        "seed": seed,
        "mode": mode,
        "scored": case.scored,
        "reason": result["reason"],
        "success": result["success"],
        "matched": result["state"].get("matched"),
        "needed": result.get("needed"),
        "moves": len(result["moves"]),
        "presses": len(result["presses"]),
        "elapsed_s": result["elapsed_s"],
    }


def pair_trial(job):
    seed, mode, path = job
    if seed in TRAIN:
        raise ValueError("test seed is in training")
    if mode not in ("bc", "buffered"):
        return one(seed, mode, checkpoint=path)
    from .fit_contact_audit import audit_trial, open_test
    from .fit_env import InsertionBench
    from .fit_eval import commands
    from .fit_rollout import execute

    margin = 0.0005 if mode == "buffered" else 0.0
    bench = InsertionBench(seed, coupler_margin=margin)
    actions, diag = commands(bench, "bc", checkpoint=path)
    row, trace = execute(bench, actions)
    row.update(mode=mode, coupler_margin_rad=margin, **diag)
    if trace:
        # Compare against a second 500 Hz integration on the same MuJoCo build.
        sha = hashlib.sha256(trace["action"].tobytes()).hexdigest()
        row["contact"] = audit_trial(row | {"sha256": sha}, trace, coupler_margin=margin)
        if seed == TEST[0]:
            row["open_control"] = open_test(row, trace, coupler_margin=margin)
    return row


def rates(rows):
    n = len(rows)
    hits = sum(bool(r["success"]) for r in rows)
    return {
        "n": n,
        "hits": hits,
        "rate": hits / n,
        "wilson95": interval(hits, n),
        "failures": dict(Counter(r["reason"] for r in rows if not r["success"])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("video", "pair"))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--task-folder", type=Path, default=ROOT.parent / "task")
    p.add_argument("--dataset", type=Path, default=FOLDER / "lerobot")
    p.add_argument("--output", type=Path, default=ROOT / "results/campaign")
    args = p.parse_args()
    if not 1 <= args.trials <= len(TEST) or args.jobs < 1:
        p.error("expected positive jobs and a trial count within the held-out split")
    args.output.mkdir(exist_ok=True, parents=True)
    report = {"mujoco": mj.__version__}
    if args.experiment == "video":
        files = catalog(args.task_folder)
        report.update(clips={k: v.name for k, v in files.items()}, motion_sha256=digest(CHECKPOINT))
        jobs = [(k, 0) for k in CASES] + [(k, 8801) for k, c in CASES.items() if c.scored]
        fn = video_trial
    else:
        path = args.output / "pair.npz"
        model = fit_checked(args.dataset, path)
        report.update(train=model.report, checkpoint_sha256=digest(path))
        jobs = [
            (i, mode, path)
            for mode in ("bc", "expert", "blind", "pixel", "buffered")
            for i in TEST[: args.trials]
        ]
        fn = pair_trial
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for row in pool.map(fn, jobs):
            print(row.get("code", ""), row["mode"], row["seed"], row["reason"], flush=True)
            rows.append(row)
    if args.experiment == "video":
        groups = {
            name: [r for r in rows if r["scored"] and r["seed"] == seed]
            for name, seed in (("reference", 0), ("new_layout", 8801))
        }
    else:
        groups = {
            name: [r for r in rows if r["mode"] == name]
            for name in sorted({r["mode"] for r in rows})
        }
    report.update(trials=rows, summary={name: rates(group) for name, group in groups.items()})
    if args.experiment == "pair":
        from .fit_contact_audit import summary

        for key in ("bc", "buffered"):
            audited = [r["contact"] for r in groups[key] if "contact" in r]
            if audited:
                report[key + "_contacts"] = summary(audited)
    write_json(args.output / (args.experiment + ".json"), report)
    print(report["summary"])


if __name__ == "__main__":
    main()
