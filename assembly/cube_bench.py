"""Run the separate OreSat assembly benchmark and a phase-conditioned cloning baseline."""

import argparse
import json
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .cube_rebuild import CubeRig, ORDER, PERIOD, HOLD, TOL_MM, TOL_DEG, ORIGINAL, scene
from .episodes import digest, write_json
from .scene import ROOT, ROBOT_XML

SCALE = np.array([0.003, 0.003, 0.0003, np.deg2rad(1.5)])
TRAIN = tuple(range(100, 110))
TEST = tuple(range(700, 712))
NOISE = (0.0, 0.05, 0.2)
STAGES = ("index", "approach", "touch", "lift", "carry", "lower", "fit", "withdraw")


def sources():
    files = [
        Path(__file__),
        Path(__file__).with_name("cube_rebuild.py"),
        ROOT / "assembly/control.py",
        ROOT / "assembly/scene.py",
        ORIGINAL,
        ROBOT_XML,
    ]
    files.extend(
        ROOT / "models" / m.get("file") for m in scene().findall("./asset/mesh")
    )
    return {str(f.resolve().relative_to(ROOT.resolve())): digest(f) for f in files}


def validate(r):
    if not r["success"]:
        if r["reason"] == "success" or r["steps"] != len(r["parts"]):
            raise ValueError("bad failure")
        return
    if (
        r["reason"] != "success"
        or r["steps"] != len(ORDER)
        or tuple(x["name"] for x in r["parts"]) != ORDER
        or len(r["retention"]) != HOLD + 1
        or len(r["clearance_m"]) != HOLD + 1
        or not np.all(np.array(r["clearance_m"]) > 0.12)
        or not np.all(np.array(r["retention"]) <= [TOL_MM, TOL_DEG])
        or not all(
            x["seat"] in ("datum", "surface")
            and 3 <= x["tips"] <= 4
            and 0 <= x["mm"] <= TOL_MM
            and 0 <= x["deg"] <= TOL_DEG
            and 0 <= x["speed_mm_s"] <= 2
            and 0 <= np.deg2rad(x["spin_deg_s"]) <= 0.02
            for x in r["parts"]
        )
    ):
        raise ValueError("invalid assembly success")


class Clone:
    """Affine pose commands at each part and time. All stages are read from training labels."""

    def __init__(self, weights, phases):
        if (
            phases.ndim != 1
            or tuple(dict.fromkeys(phases)) != STAGES
            or [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
            != list(STAGES)
            or weights.shape != (len(ORDER), 5, len(phases), 6)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("invalid motion model")
        self.weights, self.phases = weights, phases

    def __call__(self, index, measurement):
        if (
            not 0 <= index < len(ORDER)
            or np.shape(measurement) != (4,)
            or not np.isfinite(measurement).all()
        ):
            raise ValueError("invalid measurement")
        x = np.r_[1.0, measurement / SCALE]
        return np.einsum("i,ijk->jk", x, self.weights[index]), self.phases

    def save(self, path):
        np.savez_compressed(
            path,
            weights=self.weights,
            phases=self.phases,
            order=ORDER,
            period=PERIOD,
            scale=SCALE,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            if (
                tuple(d["order"]) != ORDER
                or d["period"] != PERIOD
                or not np.array_equal(d["scale"], SCALE)
            ):
                raise ValueError("incompatible checkpoint")
            return cls(d["weights"], d["phases"])


def fit(folder):
    features, targets, used = [], [], []
    phases = None
    for seed in TRAIN:
        path = folder / f"demo_{seed}.json"
        r = json.loads(path.read_text())
        validate(r)
        if r["seed"] != seed or r["policy"] != "scripted" or r["noise"] != 0:
            raise ValueError("training split mismatch")
        if not r["success"]:
            continue
        if r["labels"] != digest(path.with_suffix(".npz")):
            raise ValueError("label hash mismatch")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
            if phases is None:
                phases = d["phases"][0]
            if not np.all(d["phases"] == phases):
                raise ValueError("inconsistent phases")
            features.append(
                np.column_stack((np.ones(len(ORDER)), d["observations"] / SCALE))
            )
            targets.append(d["commands"])
            used.append(seed)
    if len(used) < 6:
        raise ValueError("insufficient successful trays")
    xs, ys = np.array(features), np.array(targets)
    weights = []
    for i in range(len(ORDER)):
        x = xs[:, i]
        if np.linalg.cond(x) > 100:
            raise ValueError("poor coverage of rack offsets")
        y = ys[:, i].reshape(len(x), -1)
        w = np.linalg.lstsq(x, y, rcond=None)[0]
        weights.append(w.reshape(5, len(phases), 6))
    return Clone(np.array(weights), phases), used


def init():
    global rig
    rig = CubeRig()


def run_one(job):
    folder, seed, noise, train, record = job
    path = folder / (
        f"demo_{seed}.json" if train else f"test_{seed}_{round(100 * noise):02}.json"
    )
    if path.exists():
        r = json.loads(path.read_text())
        validate(r)
        return r
    policy = None if train else Clone.load(folder / "clone.npz")
    r = rig.run(seed, noise=noise, record=record, policy=policy)
    validate(r)
    if r["success"] and train:
        ids, phases, a = zip(*rig.labels, strict=True)
        if not np.array_equal(np.array(ids).reshape(10, -1)[:, 0], np.arange(10)):
            raise ValueError("missing action sequence")
        np.savez_compressed(
            path.with_suffix(".npz"),
            observations=rig.measured,
            phases=np.array(phases).reshape(10, -1),
            commands=np.array(a).reshape(10, -1, 6),
        )
        r["labels"] = digest(path.with_suffix(".npz"))
    if not train:
        r["checkpoint"] = digest(folder / "clone.npz")
    if record:
        ids, phases, times, qpos, ctrl, active = zip(*rig.samples, strict=True)
        tr = folder / (path.stem + "_trace.npz")
        np.savez_compressed(
            tr, ids=ids, phases=phases, times=times, qpos=qpos, ctrl=ctrl, active=active
        )
        r["trace"] = digest(tr)
    tmp = path.with_suffix(".tmp")
    write_json(tmp, r)
    tmp.replace(path)
    return r


def summarize(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["source"] != sources():
        raise ValueError("source mismatch")
    model, used = fit(folder)
    frozen = Clone.load(folder / "clone.npz")
    if not np.array_equal(frozen.phases, model.phases) or not np.allclose(
        frozen.weights, model.weights, rtol=0, atol=1e-11
    ):
        raise ValueError("cannot reproduce checkpoint")
    sha = digest(folder / "clone.npz")
    rows = []
    summary = dict(
        used=used,
        checkpoint=sha,
        train_ticks=len(used) * len(ORDER) * len(frozen.phases),
        groups=[],
    )
    for level in NOISE:
        records = []
        for seed in TEST:
            path = folder / f"test_{seed}_{round(level * 100):02}.json"
            r = json.loads(path.read_text())
            validate(r)
            if (r["seed"], r["noise"], r["checkpoint"], r["policy"]) != (
                seed,
                level,
                sha,
                "bc",
            ) or seed in TRAIN:
                raise ValueError("test split mismatch")
            if "trace" in r and r["trace"] != digest(
                folder / (path.stem + "_trace.npz")
            ):
                raise ValueError("trace mismatch")
            records.append(r)
            mm, deg = np.max(r["retention"], axis=0) if r["retention"] else ("", "")
            rows.append(
                [
                    seed,
                    level,
                    r["steps"],
                    r["success"],
                    r["reason"],
                    r["attempt"]["name"],
                    mm,
                    deg,
                    r["time_s"],
                ]
            )
        parts = [p for r in records for p in r["parts"]]
        held = [x for r in records if r["success"] for x in r["retention"]]
        summary["groups"].append(
            dict(
                noise=level,
                n=len(records),
                success=sum(r["success"] for r in records),
                parts=len(parts),
                reasons=dict(Counter(r["reason"] for r in records)),
                seat=dict(Counter(p["seat"] for p in parts)),
                max_fit=[max(p[k] for p in parts) for k in ("mm", "deg")]
                if parts
                else None,
                max_hold=np.max(held, axis=0).tolist() if held else None,
            )
        )
    with (folder / "trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tray",
                "noise_mm_deg",
                "mounted",
                "success",
                "reason",
                "last_part",
                "hold_max_mm",
                "hold_max_deg",
                "time_s",
            ]
        )
        w.writerows(rows)
    write_json(folder / "summary.json", summary)
    print(summary, flush=True)


def main(folder, jobs):
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(
        source=sources(),
        mujoco=mj.__version__,
        numpy=np.__version__,
        train=list(TRAIN),
        test=list(TEST),
        noise=list(NOISE),
    )
    manifest = folder / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("use a new directory for changed inputs")
    write_json(manifest, spec)
    ET.ElementTree(scene()).write(folder / "scene.xml", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=jobs, initializer=init) as pool:
        plan = [(folder, s, 0.0, True, False) for s in TRAIN]
        for r in pool.map(run_one, plan):
            print("demo", r["seed"], r["steps"], r["reason"], flush=True)
        model, used = fit(folder)
        if not (folder / "clone.npz").exists():
            model.save(folder / "clone.npz")
        else:
            old = Clone.load(folder / "clone.npz")
            if not np.array_equal(old.weights, model.weights) or not np.array_equal(
                old.phases, model.phases
            ):
                raise ValueError("changed policy")
        print("fit", used, flush=True)
        plan = [(folder, s, l, False, s == TEST[0]) for l in NOISE for s in TEST]
        for r in pool.map(run_one, plan):
            print("bc", r["seed"], r["noise"], r["steps"], r["reason"], flush=True)
    summarize(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/cube_rebuild"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    main(args.out, args.jobs)
