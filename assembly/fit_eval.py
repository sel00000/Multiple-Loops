"""Fit an image-conditioned policy and test it against two matched baselines in MuJoCo."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from math import sqrt
from pathlib import Path

import mujoco as mj
import numpy as np

from . import fit_camera as camera
from . import fit_policy
from .earth_task import native, wait_until
from .episodes import digest, write_json
from .fit_env import FOLDER, OUT, PERIOD, STEPS, InsertionBench, expert
from .fit_rollout import TEST, TRAIN, execute, parallel, save_arrays

MODES = ("bc", "blind", "expert")
ROBUST = ("dim", "pixel")
POLICY = OUT / "policy.npz"


def fit_checked(dataset, checkpoint):
    """Validate the submission split before replacing any checkpoint."""
    model = fit_policy.fit(dataset)
    if tuple(model.report["train_seeds"]) != TRAIN or model.steps != STEPS:
        raise ValueError("unexpected training corpus")
    model.save(checkpoint)
    policy.cache_clear()
    return model


def train(dataset):
    model = fit_checked(dataset, POLICY)
    write_json(OUT / "train.json", model.report | {"checkpoint_sha256": digest(POLICY)})
    print(
        json.dumps(
            {
                k: v
                for k, v in model.report.items()
                if k not in ("train_seeds", "demonstrations")
            }
        )
    )


@lru_cache(maxsize=1)
def policy(checkpoint=POLICY):
    model = fit_policy.load(checkpoint)
    if tuple(model.report["train_seeds"]) != TRAIN or set(TRAIN) & set(TEST):
        raise ValueError("training and test splits")
    return model


def commands(b, mode, align=False, checkpoint=POLICY, apriltag=False):
    # Only the expert reads scene poses. For BC, diagnostic error uses the
    # simulator after the complete 25 Hz target sequence has been predicted.
    if mode == "expert":
        return expert(b), {}
    model = policy(checkpoint)
    if apriltag:
        from .apriltag import acquire, check
        obs, *_ = acquire(b, pair=True)
        return model.predict(check(obs, True), b.state()).astype(np.float32), {"apriltag": obs}
    if mode == "blind":
        return model.blind(b.state()).astype(np.float32), {}
    rgb = camera.render(b, exposure=0.8 if mode == "dim" else 1.0)
    if mode == "pixel":
        rgb = np.pad(rgb, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1].copy()
    extra = {}
    if align:
        from .fit_registration import reference_image, register

        rgb, offset = register(reference_image(model, checkpoint=checkpoint), rgb)
        extra["detected_shift_px"] = list(offset)
    actions = model(rgb, b.state()).astype(np.float32)
    error = np.linalg.norm(camera.detect(rgb) - b.layout, axis=1) * 1000
    return actions, {
        **extra,
        "camera_mm": float(error.max()),
        "initial_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
    }


def one(seed, mode, hook=None, save=False, align=False, *, checkpoint=POLICY, coupler_margin=0.0, apriltag=False):
    if mode not in MODES + ROBUST:
        raise ValueError("invalid controller")
    if save and checkpoint != POLICY:
        raise ValueError("custom checkpoints cannot overwrite primary traces")
    if align and (save or mode in ("expert", "blind")):
        raise ValueError("alignment is only for individual RGB trials")
    b = InsertionBench(seed, coupler_margin=coupler_margin)
    try:
        actions, diag = commands(b, mode, align, checkpoint, apriltag)
    except ValueError as exc:
        if not str(exc).startswith("tag_") and str(exc) not in (
            "missing or ambiguous object",
            "cropped object",
            "occluded object or damaged socket",
            "occluded cube or occupied socket",
            "invalid deck illumination",
            "unexpected object width",
            "missing edge",
            "unreliable border registration",
            "border offsets disagree",
        ):
            raise
        return {
            "mode": mode,
            "seed": seed,
            "success": False,
            "reason": "vision",
            "detail": str(exc),
        }
    report, trace = execute(b, actions, hook)
    if save and trace and mode == "bc":
        diag["sha256"] = save_arrays(FOLDER / "bc" / f"bc_{seed}.npz", trace)
    return report | diag | {"mode": mode}


def job(params):
    return one(*params, save=True)


def interval(ok, n):
    z = 1.95996398454
    p = ok / n
    half = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [
        round(min(1.0, max(0.0, (p + z * z / (2 * n) + s * half) / (1 + z * z / n))), 6)
        for s in (-1, 1)
    ]


def stats(rows):
    n = len(rows)
    good = [r for r in rows if r["success"]]
    times = [r["max_xy_mm"] for r in good]
    summary = {
        "n": n,
        "ok": len(good),
        "rate": len(good) / n,
        "wilson_95": interval(len(good), n),
        "reasons": dict(Counter(r["reason"] for r in rows)),
    }
    if good:
        summary.update(
            worst_xy_mm=max(times),
            median_xy_mm=float(np.median(times)),
            worst_deg=max(r["max_deg"] for r in good),
            shallowest_mm=min(r["min_depth_mm"] for r in good),
            min_lift_mm=min(min(r["lift_mm"]) for r in good),
        )
    if any("camera_mm" in r for r in rows):
        summary["max_camera_mm"] = max(r.get("camera_mm", 0) for r in rows)
    return summary


def evaluate(workers):
    policy.cache_clear()
    checkpoint = digest(POLICY)
    initial = {(r["initial_rgb_sha256"]) for r in policy().report["demonstrations"]}
    inputs = [(s, m) for s in TEST for m in MODES] + [
        (s, m) for s in TEST[:10] for m in ROBUST
    ]
    results = list(parallel(job, inputs, workers))
    if checkpoint != digest(POLICY):
        raise ValueError("checkpoint changed")
    trials = [r for r in results if r["mode"] in MODES]
    if any(r.get("initial_rgb_sha256") in initial for r in trials):
        raise ValueError("test image appeared in training")
    write_json(OUT / "trials.json", trials)
    write_json(OUT / "sensitivity.json", [r for r in results if r["mode"] in ROBUST])
    summary = {m: stats([r for r in results if r["mode"] == m]) for m in MODES + ROBUST}
    summary.update(
        checkpoint_sha256=checkpoint,
        duration_s=round(STEPS * PERIOD, 3),
        train=len(TRAIN),
        train_frames=len(TRAIN) * STEPS,
    )
    write_json(OUT / "summary.json", summary)
    columns = [
        "mode",
        "seed",
        "success",
        "reason",
        "step",
        "max_xy_mm",
        "max_deg",
        "min_depth_mm",
        "min_margin_mm",
        "paired_lift_s",
        "camera_mm",
        "peak_speed_fraction",
    ]
    with (OUT / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(trials)
    print(summary)


def view(stack, speed, wide, apriltag=False):
    window = None
    start = 0.0

    def display(b):
        nonlocal window, start
        if window is None:
            window = stack.enter_context(native(b.model, b.data))
            with window.lock():
                if wide:
                    window.cam.lookat[:] = [0.4, 0, 0.535]
                    window.cam.azimuth, window.cam.elevation, window.cam.distance = (
                        177,
                        -13,
                        2.96,
                    )
                else:
                    window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    window.cam.fixedcamid = b.model.camera("head_rgb").id
            start = time.monotonic()
        if window.is_running():
            wait_until(window, start + b.data.time / speed)
            if apriltag:
                from .apriltag import viewer_tags
                viewer_tags(window, b.data, True)
            window.sync()

    return display


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["run", "train", "evaluate", "all"], default="run", nargs="?"
    )
    p.add_argument("--dataset", type=Path, default=FOLDER / "lerobot")
    p.add_argument("--mode", choices=MODES + ROBUST, default="bc")
    p.add_argument(
        "--checkpoint", type=Path, default=POLICY, help="policy to run for one trial"
    )
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seed", type=int, default=TEST[0])
    p.add_argument("--view", action="store_true")
    p.add_argument("--apriltag", action="store_true", help="Use tag36h11 and registered depth for anchors")
    p.add_argument("--coupler-margin", type=float, default=0.0, help="solver activation margin (rad), run only")
    p.add_argument(
        "--align",
        action="store_true",
        help="estimate integer image shifts using both table edges before prediction",
    )
    p.add_argument(
        "--wide", action="store_true", help="inspect both arms from the front"
    )
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args(argv)
    if a.apriltag and (a.command != "run" or a.mode != "bc" or a.align):
        p.error("--apriltag requires a single bc trial without --align")
    if a.coupler_margin and a.command != "run":
        p.error("--coupler-margin applies only to one run")
    if a.checkpoint != POLICY and (a.command != "run" or a.mode == "expert"):
        p.error("--checkpoint applies only to a learned policy run")
    if a.align and (a.command != "run" or a.mode in ("expert", "blind")):
        p.error("--align requires a single RGB trial (bc, dim or pixel)")
    if a.seed < 0 or a.jobs < 1 or not 0 < a.speed <= 100:
        p.error("invalid seed, workers or speed")
    try:
        if a.command in ("train", "all"):
            train(a.dataset)
        if a.command in ("evaluate", "all"):
            evaluate(a.jobs)
        if a.command == "run":
            with ExitStack() as stack:
                hook = view(stack, a.speed, a.wide, a.apriltag) if a.view or a.wide else None
                result = one(
                    a.seed, a.mode, hook, align=a.align, checkpoint=a.checkpoint, coupler_margin=a.coupler_margin, apriltag=a.apriltag
                )
                print(json.dumps(result, indent=2))
            return 0 if result["success"] else 1
    finally:
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
