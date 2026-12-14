"""Paired holdout. Wait on the real simulation clock while averaging noisy tray poses."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .cube_rebuild import PARTS
from .earth_dual import RAD, GroundRig, rack
from .earth_learning import (
    DEFAULT,
    TEST,
    TRAIN,
    DualClone,
    read,
    require,
    signatures,
    summary,
    validate,
)
from .episodes import digest, write_json

HOLDOUT = tuple(range(8200, 8220))
REPEATS = (1, 64, 256)
STD = 0.20
RATE = 100


def measure(rig, model, seed, n):
    """The first noisy sample is shared with the ordinary one-shot controller."""
    m, d = rig.model, rig.data
    steps = round(1 / (m.opt.timestep * RATE))
    require(
        n in REPEATS and np.isclose(steps * m.opt.timestep * RATE, 1),
        "invalid measurement schedule",
    )
    inputs = []

    def averaged(index, first):
        p = PARTS[index]
        rng = np.random.default_rng([seed, 1265, index])
        noise = (
            rng.normal(size=(n - 1, 4)) * STD * np.array([0.001, 0.001, 0.0001, RAD])
        )
        samples = [first]
        rig.phase = "measure"
        for err in noise:
            for _ in range(steps):
                mj.mj_step(m, d)
                rig.check_contacts()
            mj.mj_forward(m, d)
            rig.check_contacts()
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise FloatingPointError("unstable during measurement")
            xyz, rot = rig.pose(p.name)
            yaw = Rotation.from_matrix(rot @ p.flat.T).as_rotvec()[2]
            samples.append(np.r_[xyz - rack(index), yaw] + err)
        pose = np.mean(samples, axis=0)
        inputs.append({"first": first.tolist(), "mean": pose.tolist()})
        return model(index, pose)

    r = rig.run(seed, STD, averaged)
    r.update(
        samples_per_part=n,
        rate_hz=RATE,
        inputs=inputs,
        wait_s=len(inputs) * (n - 1) / RATE,
    )
    validate(r)
    return r


def init(path):
    global sim, model
    sim = GroundRig()
    model = DualClone.load(path)


def one(args):
    folder, seed, n, key = args
    f = folder / f"mean_{seed}_{n}.json"
    if not f.exists():
        r = measure(sim, model, seed, n)
        r["model"] = key
        write_json(f.with_suffix(".tmp"), r)
        f.with_suffix(".tmp").replace(f)
    r = read(f)
    require(
        (
            r["model"],
            r["seed"],
            r["samples_per_part"],
            r["noise"],
            r["rate_hz"],
            r["policy"],
        )
        == (key, seed, n, STD, RATE, "bc"),
        "wrong repeat",
    )
    require(np.isclose(r["wait_s"], (n - 1) * len(r["inputs"]) / RATE), "bad clock")
    if r["success"]:
        require(np.isclose(r["time_s"], 116.36 + r["wait_s"]), "missing delay")
    validate(r)
    return r


def evaluate(base, jobs):
    folder = base / "sensing"
    folder.mkdir(parents=True, exist_ok=True)
    key = digest(base / "dual.npz")
    require(not set(HOLDOUT) & set(TRAIN + TEST), "overlapping seeds")
    require(
        read(base / "manifest.json")["source"] == signatures()
        and read(base / "summary.json")["model"] == key,
        "base changed",
    )
    spec = {
        "model": key,
        "code": digest(__file__),
        "seeds": list(HOLDOUT),
        "samples": list(REPEATS),
        "noise": STD,
        "hz": RATE,
    }
    path = folder / "manifest.json"
    if path.exists():
        require(spec == read(path), "protocol changed")
    else:
        require(not list(folder.glob("*.json")), "missing provenance")
        write_json(path, spec)
    data = []
    with (
        ProcessPoolExecutor(
            max_workers=jobs, initializer=init, initargs=(base / "dual.npz",)
        ) as pool,
        (folder / "trials.csv").open("w", newline="") as f,
    ):
        table = csv.writer(f)
        table.writerow(
            [
                "samples",
                "seed",
                "mounted",
                "panels",
                "reason",
                "time_s",
                "wait_s",
                "max_mm",
                "max_deg",
            ]
        )
        for n in REPEATS:
            rows = []
            for r in pool.map(one, [(folder, s, n, key) for s in HOLDOUT]):
                rows.append(r)
                print(n, r["seed"], r["reason"], len(r["parts"]), flush=True)
                table.writerow(
                    [
                        n,
                        r["seed"],
                        len(r["parts"]),
                        max(0, len(r["parts"]) - 6),
                        r["reason"],
                        r["time_s"],
                        r["wait_s"],
                        *(r["max_hold_mm_deg"] or ["", ""]),
                    ]
                )
            data.append(
                {"samples": n, "full_wait_s": 10 * (n - 1) / RATE, **summary(rows)}
            )
            f.flush()
    require(
        digest(__file__) == spec["code"]
        and signatures() == read(base / "manifest.json")["source"]
        and digest(base / "dual.npz") == key,
        "source changed",
    )
    write_json(folder / "summary.json", dict(**spec, results=data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    evaluate(args.folder, args.jobs)
