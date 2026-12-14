"""Evaluate tag36h11 pose accuracy and complete executions on paired, held-out layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from .apriltag import SIZE, acquire, check
from .campaign_dual import rates
from .control import Arm
from .episodes import rollout, write_json
from .fit_env import InsertionBench
from .fit_eval import policy as pair_model
from .fit_rollout import TEST, execute
from .policies import load_policy
from .scene import ROOT, TASKS
from .sensors import Camera


def annotated(rgb, obs, path):
    im = rgb.copy()
    for code, row in obs.items():
        pts = np.rint(row["corners"]).astype(np.int32)
        cv2.polylines(im, [pts], True, (0, 245, 183), 3, cv2.LINE_AA)
        x, y = pts.mean(0).astype(int)
        x = x + (62 if x >= im.shape[1] / 2 else -270)
        label = f"ID {code}   {row['range_m'] * 1000:.1f} mm"
        cv2.rectangle(im, (x, y - 30), (x + 205, y + 13), (9, 26, 43), -1)
        cv2.putText(
            im, label, (x + 9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (154, 249, 222), 2, cv2.LINE_AA
        )
    if not cv2.imwrite(str(path), im[:, :, ::-1]):
        raise OSError(path)


def trial(job):
    task, index, args = job
    pair = task == "pair"
    if pair:
        rig = InsertionBench(index, coupler_margin=0.0005)
    else:
        rig = Arm(task)
        rig.reset("test", index)
    row = {"task": task, "index": index, "success": False, "measurements": []}
    try:
        obs, rgb, cal, truth = acquire(rig, pair=pair)
        xy = check(obs, pair)
    except ValueError as exc:
        return row | {"reason": str(exc), "steps": 0}
    if (pair and index == TEST[0]) or (task == "panel_mount" and index == 0):
        annotated(rgb, obs, args.out / ("tag_pair.png" if pair else "tag_table.png"))
    if pair:
        actions = pair_model(args.checkpoint).predict(xy, rig.state()).astype(np.float32)
        outcome, _ = execute(rig, actions)
        row.update(steps=len(actions), policy="buffered")
    else:
        actor = cached_actor(task, args.root)
        camera = Camera(rig)
        try:
            meta = rollout(rig, "test", index, camera, actor, tags=obs)
        finally:
            camera.close()
        outcome = meta["outcome"]
        row.update(steps=meta["steps"], policy="guided")
    # Score only after commanding the robot. Calibration and measurements stay separate.
    for code, r in obs.items():
        gt = truth[code]
        distance = float(np.linalg.norm(gt - cal.origin))
        row["measurements"].append(
            dict(
                id=code,
                **r,
                reference_range_m=distance,
                mono_error_mm=1000 * abs(r["mono_range_m"] - distance),
                fused_error_mm=1000 * abs(r["range_m"] - distance),
                xy_error_mm=1000 * float(np.linalg.norm(np.array(r["xyz_m"])[:2] - gt[:2])),
            )
        )
    return row | {"success": outcome["success"], "reason": outcome["reason"], "outcome": outcome}


@lru_cache(maxsize=2)
def cached_actor(task, root):
    return load_policy(
        SimpleNamespace(root=root, task=task, policy="guided", gravity="earth", checkpoint=None),
        task,
    )


def stats(rows):
    tags = [t for r in rows for t in r["measurements"]]
    return {
        **rates(rows),
        "tags": len(tags),
        "readable_layouts": sum(bool(r["measurements"]) for r in rows),
        "errors_p50_p95_max": {
            k: np.percentile([t[k] for t in tags], [50, 95, 100]).tolist() if tags else None
            for k in ("mono_error_mm", "fused_error_mm", "xy_error_mm", "rmse_px")
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/table"))
    p.add_argument("--out", type=Path, default=ROOT / "results/campaign")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "results/campaign/pair.npz")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--trials", type=int, default=10)
    args = p.parse_args()
    if not 0 < args.trials <= len(TEST) or args.jobs < 1:
        p.error("invalid jobs or trials")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [*TASKS, "pair"]
    jobs = [
        (task, i, args)
        for task in tasks
        for i in (TEST[: args.trials] if task == "pair" else range(args.trials))
    ]
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for row in pool.map(trial, jobs):
            print(row["task"], row["index"], row["reason"], flush=True)
            rows.append(row)
    summary = {task: stats([r for r in rows if r["task"] == task]) for task in tasks}
    summary["table"] = stats([r for r in rows if r["task"] != "pair"])
    write_json(
        args.out / "tags.json",
        {
            "mujoco": mj.__version__,
            "opencv": cv2.__version__,
            "resolution": [960, 1280],
            "size_m": SIZE,
            "family": "36h11",
            "summary": summary,
            "trials": rows,
        },
    )
    print(summary["table"], summary["pair"])


if __name__ == "__main__":
    main()
