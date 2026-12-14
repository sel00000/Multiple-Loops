"""Run every v1 episode once, verify the files independently, or repeat the simulation."""

import argparse
import json
import multiprocessing
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import HERE, MODEL, PINS, ROOT, conditions, digest, packed, score, validate
from .worker import execute

DEFAULT = ROOT / "results/autonomy/dex"
WEIGHTS = ROOT / "runs/autonomy/unified.npz"


def identity():
    import mujoco

    sources = [
        ROOT / "assembly" / f"{name}.py"
        for name in (
            "autonomous",
            "unified_model",
            "mission",
            "workcell",
            "cell_vision",
            "transfer_cases",
            "scene",
            "episodes",
            "control",
        )
    ]
    robot = ROOT / "models/a0912_2f85_from_urdf.xml"
    sources.extend(
        [
            HERE / "__init__.py",
            HERE / "__main__.py",
            HERE / "worker.py",
            robot,
            ROOT / "scripts/offline_autonomy.sh",
            ROOT / "scripts/airgap/sitecustomize.py",
        ]
    )
    sources.extend(
        robot.parent / mesh.attrib["file"]
        for mesh in ET.parse(robot).findall("./asset/mesh")
    )
    return {
        "weights": digest(WEIGHTS),
        "metadata": digest(WEIGHTS.with_suffix(".json")),
        "upstream": digest(PINS),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "files": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
    }


def simulate(cases, jobs):
    with ProcessPoolExecutor(
        jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        # Bound outstanding work so an exception cannot queue the rest of the run.
        batch = jobs * 3
        for start in range(0, len(cases), batch):
            subset = cases[start : start + batch]
            for i, record in enumerate(pool.map(execute, subset), start=start + 1):
                yield record
                if i % 10 == 0:
                    print(f"{i}/{len(cases)} episodes", flush=True)


def report_for(path, initial):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    reports = score(rows, initial)
    if initial != identity():
        raise ValueError("Inputs changed during execution")
    return {
        "scope": "Local A0912 MuJoCo spatial port only. No native DexBench score.",
        "mapping": {"m1": "drawer to square peg", "m2": "S2 to rectangular connector"},
        "predicate": "assembly.episodes.Score via Workcell",
        "identity": initial,
        "episodes_sha256": digest(path),
        "reports": reports,
    }


def run(directory, jobs):
    initial = identity()
    cases = conditions()
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "episodes.jsonl"
    report = directory / "report.json"
    if report.exists() or path.exists():
        raise FileExistsError(
            f"Existing evaluation in {directory}. Use --verify or another --output."
        )
    with path.open("x", encoding="utf-8") as stream:
        for record, case in zip(simulate(cases, jobs), cases, strict=True):
            stream.write(packed(record) + "\n")
            stream.flush()
            validate(record, case, initial)
    data = report_for(path, initial)
    with report.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return data


def verify(directory, jobs, replay=False):
    path = directory / "episodes.jsonl"
    data = report_for(path, identity())
    if packed(data) != packed(json.loads((directory / "report.json").read_bytes())):
        raise ValueError("Stored report, episode log, weights or source mismatch")
    if replay:
        for i, (line, fresh) in enumerate(
            zip(
                path.read_bytes().splitlines(),
                simulate(conditions(), jobs),
                strict=True,
            )
        ):
            if line != packed(fresh).encode():
                raise ValueError(f"Simulation replay differs at episode {i}")
        if identity() != data["identity"]:
            raise ValueError("Inputs changed during replay")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="check inputs and rescore from disk"
    )
    mode.add_argument(
        "--replay",
        action="store_true",
        help="also repeat all episodes and compare logs",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if args.verify or args.replay:
        data = verify(args.output, args.jobs, args.replay)
    else:
        data = run(args.output, args.jobs)
    print(data["scope"])
    for task, report in data["reports"].items():
        for cell, values in report["community"][MODEL]["cells"].items():
            print(task, cell, f"{values['k']}/{values['n']}", values["ci95"])


if __name__ == "__main__":
    main()
