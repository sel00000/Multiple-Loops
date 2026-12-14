"""Render the exact pre-action states at 25 Hz and export a local training-only dataset."""

import argparse
import json
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np

from . import fit_camera
from .episodes import digest, write_json
from .fit_env import FOLDER, OUT, STEPS, InsertionBench
from .fit_rollout import TRAIN, generate, parallel, save_arrays


def images(row, dest, resume=False, *, source=None):
    seed = row["seed"]
    source = FOLDER / "expert" if source is None else source
    file = source / f"ik_{seed}.npz"
    if not row["success"] or digest(file) != row["sha256"]:
        raise ValueError("unverified demonstration")
    target = dest / f"head_{seed}.npz"
    receipt = target.with_suffix(".json")
    signature = {
        "expert": row["sha256"],
        "camera": digest(Path(fit_camera.__file__)),
        "env": digest(Path(__file__).with_name("fit_env.py")),
        "collector": digest(Path(__file__)),
        "mujoco": mj.__version__,
    }
    if resume and target.is_file() and receipt.is_file():
        try:
            previous = json.loads(receipt.read_text(encoding="utf-8"))
        except ValueError:
            previous = None
        if (
            isinstance(previous, dict)
            and previous.get("signature") == signature
            and digest(target) == previous.get("sha256")
        ):
            return {"seed": seed, "sha256": previous["sha256"]}
    rig = InsertionBench(seed)
    with np.load(file, allow_pickle=False) as f:
        records = {k: f[k] for k in ("seed", "timestamp", "state", "action")}
        q = f["qpos"]
    rgb = np.empty((STEPS, fit_camera.HEIGHT, fit_camera.WIDTH, 3), np.uint8)
    for j, pose in enumerate(q):
        rig.data.qpos[:] = pose
        mj.mj_fwdPosition(rig.model, rig.data)
        if not np.array_equal(records["state"][j], rig.state()):
            raise ValueError("proprioception does not match renderer")
        rgb[j] = fit_camera.render(rig)
    sha = save_arrays(target, records | {"rgb": rgb})
    pending = receipt.with_suffix(".json.part")
    write_json(pending, {"signature": signature, "sha256": sha})
    pending.replace(receipt)
    return {"seed": seed, "sha256": sha}


def render(workers, dest, resume=False, *, source=None, records=OUT, seeds=TRAIN):
    rows = json.loads((records / "expert.json").read_text())
    if tuple(r["seed"] for r in rows) != seeds:
        raise ValueError("train split mismatch")
    dest.mkdir(parents=True, exist_ok=True)
    expected = {f"head_{i}.npz" for i in seeds}
    if any(p.name not in expected for p in dest.glob("*.npz")):
        raise ValueError("unexpected source episodes")
    outputs = list(
        parallel(
            partial(images, dest=dest, resume=resume, source=source), rows, workers
        )
    )
    if {p.name for p in dest.glob("*.npz")} != expected:
        raise ValueError("unexpected source episodes")
    write_json(records / "capture.json", outputs)


def build(raw, output, *, records=OUT, seeds=TRAIN):
    from .fit_lerobot import build as export

    manifest = json.loads((records / "capture.json").read_text())
    seen = {p.name: digest(p) for p in raw.glob("*.npz")}
    if tuple(m["seed"] for m in manifest) != seeds or seen != {
        f"head_{m['seed']}.npz": m["sha256"] for m in manifest
    }:
        raise ValueError("unexpected source episodes")
    report = export(raw, output)
    write_json(records / "lerobot.json", report)
    print(report)


def regenerate(directory, count, jobs, step, resume):
    """Keep new traces, images, provenance and dataset out of the scored folders."""
    if not (1 <= count <= len(TRAIN)) or jobs < 1:
        raise ValueError("invalid number of episodes or workers")
    if any(directory.resolve().is_relative_to(p.resolve()) for p in (FOLDER, OUT)):
        raise ValueError("choose a separate work directory")
    if directory.exists() and (
        not directory.is_dir()
        or (
            step != "export"
            and any(directory.iterdir())
            and not (resume and (directory / "expert.json").is_file())
        )
    ):
        raise ValueError(
            "choose a new folder, or use --resume for an interrupted capture"
        )
    seeds = TRAIN[:count]
    source, raw, output = (
        directory / "expert",
        directory / "head",
        directory / "lerobot",
    )
    if output.exists():
        raise FileExistsError(output)
    workers = min(jobs, count)
    manifest = directory / "expert.json"
    if manifest.exists():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        if tuple(r["seed"] for r in rows) != seeds:
            raise ValueError("resume with the original --episodes count")
        if not all(
            row["success"] and digest(source / f"ik_{row['seed']}.npz") == row["sha256"]
            for row in rows
        ):
            raise ValueError("unverified demonstration")
    elif step == "export":
        raise ValueError("render the demonstrations before export")
    else:
        rows = list(parallel(partial(generate, directory=source), seeds, workers))
        if not all(r["success"] for r in rows):
            raise ValueError("invalid expert run")
        write_json(manifest, rows)
    if step != "export":
        render(workers, raw, resume, source=source, records=directory, seeds=seeds)
    if step != "render":
        build(raw, output, records=directory, seeds=seeds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--raw", type=Path, default=FOLDER / "head")
    p.add_argument("--dataset", type=Path, default=FOLDER / "lerobot")
    p.add_argument("--step", choices=("render", "export", "both"), default="both")
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse previously hashed, complete RGB captures",
    )
    p.add_argument(
        "--regenerate",
        type=Path,
        help="rebuild IK demonstrations and images into this isolated folder",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=len(TRAIN),
        help="prefix of the training split for --regenerate",
    )
    args = p.parse_args()
    if args.regenerate is not None:
        if args.raw != FOLDER / "head" or args.dataset != FOLDER / "lerobot":
            p.error("--regenerate creates its own head/ and lerobot/ folders")
        regenerate(args.regenerate, args.episodes, args.jobs, args.step, args.resume)
        raise SystemExit(0)
    if args.episodes != len(TRAIN) or args.jobs < 1:
        p.error("use positive --jobs and only set --episodes for --regenerate")
    if args.raw.resolve() == args.dataset.resolve():
        p.error("raw and dataset folders must differ")
    if (
        args.step != "render"
        and args.dataset.exists()
        and (not args.dataset.is_dir() or any(args.dataset.iterdir()))
    ):
        p.error("choose an empty --dataset folder")
    if args.step != "export":
        render(args.jobs, args.raw, resume=args.resume)
    if args.step != "render":
        build(args.raw, args.dataset)
