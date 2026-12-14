"""Frozen, reproducible V-frame trials with serial and paired arm controls."""

import argparse
import csv
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median

import mujoco as mj
import numpy as np

from .earth_learning import read, require
from .episodes import digest, write_json
from .scene import ROOT
from .transfer_bench import TEST, TRACE, stats
from .transfer_cases import CASES
from .transfer_rig import CHECKPOINT
from .vision_task import run

RUN = ROOT / "runs/vision"
OUT = ROOT / "results/vision"


def jobs():
    for c in CASES:
        yield c, 0, "nominal"
    for c, item in CASES.items():
        if item.scored and c != "08":
            yield c, 0, "serial"
    for seed in TEST:
        for c, item in CASES.items():
            if item.scored:
                yield c, seed, "perturb"
    yield "08", 8800, "normal"
    for seed in (0, 8801, 8802, 8803, 8804, 8805):
        yield "08", seed, "centre"
    for seed in (8801, 8802, 8803, 8804, 8805):
        yield "08", seed, "blocked"
    for seed in (7405, 8801, 8802, 8803, 8804, 8805):
        yield "08", seed, "both"


def key(code, seed, mode):
    return f"{code}_{mode}_{seed}"


def lock(recovery):
    critical = [
        "vision_rig",
        "vision_camera",
        "vision_task",
        "vision_buttons",
        "vision_motion",
        "transfer_plan",
        "transfer_rig",
        "transfer_cases",
        "transfer_bench",
        "earth_dual",
        "cube_rebuild",
        "earth_learning",
        "scene",
        "control",
    ]
    if recovery:
        critical.append("vision_recovery")
    files = [ROOT / "assembly" / (m + ".py") for m in critical]
    files.extend(
        (
            Path(__file__),
            ROOT / "assembly/carrier.py",
            CHECKPOINT,
            ROOT / "Benchmark/rigs/robot.py",
            ROOT / "models/a0912_2f85_from_urdf.xml",
        )
    )
    files.extend(
        sorted(
            (
                ROOT
                / "models/doosan-robot2/dsr_description2/mujoco_models/a0912/assets"
            ).glob("*.stl")
        )
    )
    files.extend(
        sorted((ROOT / "models/mujoco_menagerie/robotiq_2f85/assets").glob("*.stl"))
    )
    return {
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "sources": {
            p.resolve().relative_to(ROOT.resolve()).as_posix(): digest(p) for p in files
        },
    }


def record(rig, path):
    streams = {
        k: np.asarray(v)
        for k, v in zip(TRACE, zip(*rig.samples, strict=True), strict=True)
    }
    require(len(rig.timeseries) == len(rig.samples), "missing parallel measurements")
    hands = np.asarray(rig.timeseries)
    streams["loads"] = hands[:, :2]
    streams["moving"] = np.asarray([x[2:] for x in rig.timeseries], dtype=bool)
    np.savez_compressed(path, **streams)
    return digest(path)


def worker(base, job):
    code, seed, mode = job
    name = key(*job)
    file = base / (name + ".json")
    if not file.exists():
        log = (
            mode == "nominal"
            or code == "08"
            or (mode == "serial" and code in ("06", "24", "27"))
        )
        photos = base / "cameras" / code if mode == "nominal" else None
        rig, r = run(CASES[code], seed, mode=mode, record=log, photos=photos)
        if log:
            r["trace"] = record(rig, file.with_suffix(".npz"))
        if photos:
            r["frames"] = {p.name: digest(p) for p in sorted(photos.glob("*.npz"))}
        if code == "08" and r["success"]:
            demo = base / "experts" / (name + ".npz")
            demo.parent.mkdir(exist_ok=True)
            np.savez_compressed(demo, **rig.expert)
            r["demonstration"] = digest(demo)
        write_json(file.with_suffix(".tmp"), r)
        file.with_suffix(".tmp").replace(file)
    r = read(file)
    require((r["code"], r["seed"], r["mode"]) == job, "wrong trial")
    if "trace" in r:
        require(digest(file.with_suffix(".npz")) == r["trace"], "trace integrity")
    return r


def results(base):
    return [read(base / (key(*j) + ".json")) for j in jobs()]


def summarize(rows):
    out = {}
    for name in ("nominal", "perturb", "serial"):
        group = [x for x in rows if x["mode"] == name and x["scored"]]
        out[name] = stats(group)
        out[name].update(median_s=round(median(x["elapsed_s"] for x in group), 2))
    out["recovery"] = {}
    for centre, blocked in ((False, False), (False, True), (True, False), (True, True)):
        group = [
            r
            for r in rows
            if r["code"] == "08" and r["centre"] == centre and r["blocked"] == blocked
        ]
        out["recovery"][
            ("centre" if centre else "low") + ("_blocked" if blocked else "")
        ] = stats(group)
    out["paired"] = {}
    codes = [
        x["code"]
        for x in rows
        if x["mode"] == "serial"
        and x["success"]
        and any(
            y["mode"] == "nominal" and y["success"] and y["code"] == x["code"]
            for y in rows
        )
    ]
    for mode in ("nominal", "serial"):
        runs = [r for r in rows if r["mode"] == mode and r["code"] in codes]
        out["paired"][mode] = {
            "n": len(runs),
            "seconds": round(sum(r["time_s"] for r in runs), 2),
            "handoffs": sum(r["handoffs"] for r in runs),
            "moves": sum(len(r["moves"]) for r in runs),
            "parallel_s": sum(r["parallel_ticks"] for r in runs) / 25,
            "dual_hold_s": sum(r["dual_hold_ticks"] for r in runs) / 25,
        }
    seen = [s["error"] for r in rows for s in r["scans"]]
    out["camera"] = {
        "scans": len(seen),
        "incomplete": sum(not s["complete"] for s in seen),
        "max_start_mm": max(
            x["scans"][0]["error"].get("max_mm", 0) for x in rows if x["scans"]
        ),
        "max_goal_mm": max(x["goal_error"].get("max_mm", 0) for x in rows),
        "bad_bits": sum(s.get("incorrect", 0) for s in seen),
        "max_scan_mm": max(s.get("max_mm", 0) for s in seen),
    }
    return out


def publish(base):
    rows = results(base)
    out = summarize(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(OUT / "summary.json", out)
    with (OUT / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "task",
                "mode",
                "seed",
                "success",
                "reason",
                "seconds",
                "finished_by_120s",
                "matched",
                "needed",
                "moves",
                "handoffs",
                "presses",
                "parallel_s",
                "dual_hold_s",
                "scans",
                "max_scan_mm",
                "max_goal_mm",
                "blocked",
                "centre",
                "expert_sha256",
            ]
        )
        for r in rows:
            scored = r["scored"]
            w.writerow(
                [
                    r["code"],
                    CASES[r["code"]].title,
                    r["mode"],
                    r["seed"],
                    r["success"],
                    r["reason"],
                    r["elapsed_s"],
                    r["success"] and r["elapsed_s"] <= 120 if scored else "",
                    r["state"]["matched"] if scored else "",
                    r["needed"] if scored else "",
                    len(r["moves"]),
                    r["handoffs"],
                    len(r["presses"]),
                    r["parallel_ticks"] / 25,
                    r["dual_hold_ticks"] / 25,
                    len(r["scans"]),
                    max((s["error"].get("max_mm", 0) for s in r["scans"]), default=None)
                    if not r["bits0"]
                    else "",
                    r["goal_error"].get("max_mm", ""),
                    r.get("blocked"),
                    r.get("centre"),
                    r.get("demonstration"),
                ]
            )
    print(out)


def batch(base, workers, scope):
    base.mkdir(exist_ok=True, parents=True)
    versions = {}
    for is08, name in ((False, "tasks"), (True, "recovery")):
        if scope not in (name, "all"):
            continue
        versions[is08] = lock(is08)
        path = base / ("manifest_" + name + ".json")
        if path.exists():
            require(
                versions[is08] == read(path), "version mismatch, select a clean folder"
            )
        else:
            write_json(path, versions[is08])
    inputs = [j for j in jobs() if (j[0] == "08") in versions]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = {pool.submit(worker, base, j): j for j in inputs}
        for n, res in enumerate(as_completed(tasks), 1):
            r = res.result()
            print(
                n,
                key(*tasks[res]),
                r["reason"],
                r["state"]["matched"],
                r["elapsed_s"],
                flush=True,
            )
    for flag, source in versions.items():
        require(source == lock(flag), "source changed during evaluation")
    if all((base / (key(*j) + ".json")).exists() for j in jobs()):
        publish(base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUN / "bench")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--scope", choices=("tasks", "recovery", "all"), default="all")
    a = p.parse_args()
    batch(a.out, a.jobs, a.scope)
