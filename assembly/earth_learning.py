"""Collect bimanual demonstrations and fit paired Cartesian and fixture commands."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .cube_rebuild import ORDER, PERIOD, TOL_DEG, TOL_MM
from .earth_dual import OFFSETS, TASK, GroundRig, check_slide, make_scene
from .episodes import digest, write_json
from .scene import ROBOT_XML, ROOT

TRAIN = tuple(range(40, 50))
TEST = tuple(range(8100, 8120))
NOISE = (0.0, 0.05, 0.20)
DEFAULT = Path("runs/earth_dual")
BASE_PHASES = (
    "index",
    "approach",
    "touch",
    "lift",
    "carry",
    "lower",
    "fit",
    "withdraw",
    "unbrace",
    "park",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signatures():
    items = [
        Path(__file__),
        ROOT / "assembly/earth_dual.py",
        ROOT / "assembly/scene.py",
        ROOT / "assembly/control.py",
        ROOT / "assembly/cube_rebuild.py",
        ROOT / "models/oresat_1u/satellite.xml",
        ROBOT_XML,
    ]
    items.extend(
        ROOT / "models" / m.get("file") for m in make_scene().findall("./asset/mesh")
    )
    return {str(p.resolve().relative_to(ROOT.resolve())): digest(p) for p in items}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(r):
    require(r["task"] == TASK and r["policy"] in ("expert", "bc"), "unknown protocol")
    require(len(r["parts"]) <= 10, "too many parts")
    for i, x in enumerate(r["parts"]):
        require(
            x["name"] == ORDER[i]
            and x["arm"] == i % 2
            and 3 <= x["tips"] <= 4
            and x["seat"] in ("surface", "datum"),
            "pickup, seat or arm mismatch",
        )
        require(
            0 <= x["mm"] <= TOL_MM
            and 0 <= x["deg"] <= TOL_DEG
            and 0 <= x["speed_mm_s"] <= 2
            and 0 <= np.deg2rad(x["spin_deg_s"]) <= 0.02,
            "bad fit",
        )
        require(
            x["brace_min_n"] >= 1
            and x["brace_max_n"] >= x["brace_min_n"]
            and x["brace_ticks"] == (128 if i >= 6 else 45),
            "unsupported placement",
        )
        if i == 3:
            require(
                np.all(np.array(x["loop_error"]) <= [TOL_MM, TOL_DEG]), "open corner"
            )
        if i >= 6:
            check_slide(x["slide_m"], x["end_stop_n"] > 0.01)
            require(
                len(x["slide_m"]) == 88
                and x["physics_samples"] == 1760
                and x["travel_mm"] >= 100
                and np.isclose(
                    x["travel_mm"],
                    1000 * (x["slide_m"][-1][0] - x["slide_m"][0][0]),
                    atol=1e-8,
                    rtol=0,
                ),
                "incomplete rail path",
            )
    valid = (
        len(r["parts"]) == 10
        and r["hold_samples"] == 501
        and len(r["loads_n"]) == len(r["retention"]) == len(r["clearance_m"]) == 26
        and min(r["clearance_m"]) > 0.12
        and all(9.3 < x < 10.3 for x in r["loads_n"][-6:])
        and np.all(np.array(r["retention"]) <= [TOL_MM, TOL_DEG])
        and np.all(np.array(r["max_hold_mm_deg"]) <= [TOL_MM, TOL_DEG])
    )
    require(
        bool(valid) == r["success"] == (r["reason"] == "success"),
        "inconsistent outcome",
    )


class DualClone:
    def __init__(self, weights, phases, ids):
        self.weights, self.phases, self.ids = weights, phases, ids
        require(
            weights.shape == (5, len(ids), 11)
            and phases.shape == ids.shape
            and np.isfinite(weights).all(),
            "invalid pose sequence",
        )
        require(
            np.all(np.diff(ids) >= 0) and set(ids) == set(range(10)),
            "unexpected part sequence",
        )
        for i in range(10):
            seq = phases[ids == i]
            stages = tuple(v for j, v in enumerate(seq) if j == 0 or seq[j - 1] != v)
            expected = (
                BASE_PHASES if i < 6 else (*BASE_PHASES[:6], "slide", *BASE_PHASES[6:])
            )
            require(
                stages == expected and len(seq) == (246 if i < 6 else 329),
                "incompatible stage order",
            )

    def __call__(self, i, measurement):
        require(
            0 <= i < 10
            and np.shape(measurement) == (4,)
            and np.isfinite(measurement).all(),
            "invalid measurement",
        )
        indices = self.ids == i
        poses = np.einsum(
            "j,jtk->tk", np.r_[1.0, measurement / OFFSETS], self.weights[:, indices, :]
        )
        return zip(self.phases[indices].tolist(), poses, strict=True)

    def save(self, path):
        np.savez_compressed(
            path,
            task=TASK,
            order=ORDER,
            command=self.weights,
            phase=self.phases,
            part=self.ids,
            gravity=[0, 0, -9.81],
            period=PERIOD,
            scale=OFFSETS,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            require(
                d["task"] == TASK
                and tuple(d["order"]) == ORDER
                and np.array_equal(d["gravity"], [0, 0, -9.81])
                and d["period"] == PERIOD
                and np.array_equal(d["scale"], OFFSETS),
                "incompatible model",
            )
            return cls(d["command"], d["phase"], d["part"])


def fit(folder):
    x, y, used = [], [], []
    phase = ids = None
    for seed in TRAIN:
        path = folder / f"expert_{seed}.json"
        r = read(path)
        validate(r)
        require(
            r["seed"] == seed and r["noise"] == 0.0 and r["policy"] == "expert",
            "training leakage",
        )
        if not r["success"]:
            continue
        data = path.with_suffix(".npz")
        require(digest(data) == r["labels_sha256"], "demonstration changed")
        with np.load(data, allow_pickle=False) as d:
            if phase is None:
                phase, ids = d["phase"], d["part"]
            require(
                np.array_equal(d["phase"], phase) and np.array_equal(d["part"], ids),
                "unequal cycles",
            )
            x.append(np.column_stack((np.ones(10), d["measurement"] / OFFSETS)))
            y.append(d["commands"])
            used.append(seed)
    require(len(used) >= 6, "insufficient complete demonstrations")
    weights = np.zeros((5, len(ids), 11))
    x, y = np.array(x), np.array(y)
    for i in range(10):
        require(np.linalg.cond(x[:, i]) < 100, "poor coverage")
        cols = ids == i
        w = np.linalg.lstsq(x[:, i], y[:, cols].reshape(len(x), -1), rcond=None)[0]
        weights[:, cols] = w.reshape(5, -1, 11)
    return DualClone(weights, phase, ids), used


def init():
    global rig
    rig = GroundRig()


def one(job):
    folder, seed, level = job
    expert = level is None
    file = folder / (
        f"expert_{seed}.json" if expert else f"bc_{seed}_{round(level * 100):02}.json"
    )
    if file.exists():
        r = read(file)
    else:
        model = None if expert else DualClone.load(folder / "dual.npz")
        record = not expert and seed == TEST[0]
        r = rig.run(seed, noise=level or 0.0, policy=model, record=record)
        validate(r)
        if expert and r["success"]:
            ids, phase, actions = zip(*rig.labels, strict=True)
            np.savez_compressed(
                file.with_suffix(".npz"),
                measurement=rig.measured,
                part=ids,
                phase=phase,
                commands=actions,
            )
            r["labels_sha256"] = digest(file.with_suffix(".npz"))
        if not expert:
            r["model"] = digest(folder / "dual.npz")
        if record:
            trace = file.with_suffix(".npz")
            rows = zip(*rig.samples, strict=True)
            np.savez_compressed(
                trace,
                **dict(
                    zip(
                        ("part", "phase", "time", "qpos", "ctrl", "active", "support"),
                        rows,
                        strict=True,
                    )
                ),
            )
            r["trace"] = digest(trace)
        temp = file.with_suffix(".tmp")
        write_json(temp, r)
        temp.replace(file)
    validate(r)
    require(
        r["seed"] == seed
        and r["noise"] == (level or 0.0)
        and r["policy"] == ("expert" if expert else "bc"),
        "wrong trial",
    )
    if not expert:
        require(r["model"] == digest(folder / "dual.npz"), "weights changed")
    return r


def summary(rows):
    parts = [p for r in rows for p in r["parts"]]
    solar = [p for p in parts if "travel_mm" in p]
    held = [r["max_hold_mm_deg"] for r in rows if r["success"]]

    def limits(xs):
        return [min(xs), max(xs)] if xs else None

    return {
        "n": len(rows),
        "complete": sum(r["success"] for r in rows),
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "mounted": len(parts),
        "panels": len(solar),
        "panels_attempted": sum(min(4, max(0, len(r["parts"]) - 5)) for r in rows),
        "four_panels": sum(len(r["parts"]) == 10 for r in rows),
        "by_panel": {k: sum(p["name"] == k for p in solar) for k in ORDER[6:]},
        "brace_n": limits(
            [p[k] for p in parts for k in ("brace_min_n", "brace_max_n")]
        ),
        "travel_mm": limits([p["travel_mm"] for p in solar]),
        "stop_n": limits([p["end_stop_n"] for p in solar]),
        "max_fit_mm_deg": [max(p[k] for p in parts) for k in ("mm", "deg")]
        if parts
        else None,
        "max_hold_mm_deg": np.max(held, axis=0).tolist() if held else None,
    }


def evaluate(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    meta = folder / "manifest.json"
    spec = {
        "source": signatures(),
        "train": list(TRAIN),
        "test": list(TEST),
        "noise": list(NOISE),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
    }
    require(not set(TRAIN) & set(TEST), "overlapping splits")
    if meta.exists():
        require(read(meta) == spec, "experiment inputs changed")
    else:
        require(not list(folder.glob("*.json")), "missing manifest")
        write_json(meta, spec)
    with ProcessPoolExecutor(max_workers=jobs, initializer=init) as pool:
        for r in pool.map(one, [(folder, seed, None) for seed in TRAIN]):
            print("demo", r["seed"], r["reason"], len(r["parts"]), flush=True)
        bc, used = fit(folder)
        path = folder / "dual.npz"
        if path.exists():
            old = DualClone.load(path)
            require(
                np.array_equal(bc.weights, old.weights)
                and np.array_equal(bc.phases, old.phases),
                "weight mismatch",
            )
        else:
            bc.save(path)
        print("trained", used, flush=True)
        report = {
            "model": digest(path),
            "expert_seeds": used,
            "training_ticks": len(used) * len(bc.ids),
            "results": [],
        }
        with (folder / "trials.csv").open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(
                [
                    "seed",
                    "noise_mm_deg",
                    "mounted",
                    "panels",
                    "success",
                    "reason",
                    "last",
                    "peak_mm",
                    "peak_deg",
                    "time_s",
                ]
            )
            for level in NOISE:
                rows = []
                for r in pool.map(one, [(folder, seed, level) for seed in TEST]):
                    n = len(r["parts"])
                    rows.append(r)
                    table.writerow(
                        [
                            r["seed"],
                            level,
                            n,
                            max(0, n - 6),
                            r["success"],
                            r["reason"],
                            r["attempt"]["name"],
                            *(r["max_hold_mm_deg"] or ["", ""]),
                            r["time_s"],
                        ]
                    )
                    print("test", r["seed"], level, n, r["reason"], flush=True)
                report["results"].append({"noise": level, **summary(rows)})
                f.flush()
    require(spec["source"] == signatures(), "changed code")
    write_json(folder / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.out, args.jobs)
