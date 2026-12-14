"""Pre-action recording, contact evidence and independent success checks for dual insertion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np

from .episodes import digest, write_json
from .fit_env import (
    DECK,
    EDGE,
    FOLDER,
    HEIGHT,
    INNER,
    KEYS,
    LABELS,
    OUT,
    PERIOD,
    STEPS,
    Collision,
    InsertionBench,
    expert,
)
from .vision_rig import SPEED

TRAIN = tuple(range(41000, 41096))
TEST = tuple(range(62000, 62050))
HOLD = 26
MIN_LIFT = 0.060
MIN_DEPTH = 0.0175
MAX_XY = 0.0015
MAX_DEG = 1.0


def frames(b):
    """Return measurements from physics. The learned controller never receives this data."""
    d = b.data
    ids = b.part_ids
    positions = d.xpos[ids]
    R = d.xmat[ids].reshape(2, 3, 3)
    error = np.linalg.norm(positions[:, :2] - b.layout[2:], axis=1)
    angles = np.degrees(
        np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    )
    radii = EDGE / 2 * np.sum(abs(R), axis=2)
    margin = INNER / 2 - np.max(
        abs(positions[:, :2] - b.layout[2:]) + radii[:, :2], axis=1
    )
    # Shallowest bottom corner determines insertion, even for a tilted part.
    bottom = positions[:, 2] + EDGE / 2 * (
        abs(R[:, 2, 0]) + abs(R[:, 2, 1]) - R[:, 2, 2]
    )
    depth = DECK + HEIGHT - bottom
    vel = np.stack([d.joint("free_" + k).qvel for k in KEYS])
    touching = {frozenset(c.geom) for c in d.contact if c.dist <= 0}
    supports = np.array([frozenset((b.surface, b.blocks[k])) in touching for k in KEYS])
    still = (np.linalg.norm(vel[:, :3], axis=1) < 0.01) & (
        np.linalg.norm(vel[:, 3:], axis=1) < 0.1
    )
    return np.stack([error, angles, margin, depth, supports, still], axis=1)


def assess(final, force, rise, off, clear, initial):
    error, angle, clearance, depth, support, still = final.transpose(2, 0, 1)
    high = (rise >= MIN_LIFT) & np.all(force > 0, axis=-1)
    both = high.all(axis=1)
    tests = {
        "initial_overlap": initial,
        "no_paired_lift": both.any(),
        "not_released": off.all() and clear.all() and not force[-HOLD:].any(),
        "position": (error <= MAX_XY).all(),
        "rotation": (angle <= MAX_DEG).all(),
        "rim_overlap": (clearance >= 0).all(),
        "not_seated": (depth >= MIN_DEPTH).all() and support.all(),
        "motion": still.all(),
    }
    failed = [k for k, ok in tests.items() if not ok]
    return {
        "success": not failed,
        "reason": failed[0] if failed else "success",
        "failures": failed,
        "max_xy_mm": float(1000 * error.max()),
        "max_deg": float(angle.max()),
        "min_depth_mm": float(1000 * depth.min()),
        "min_margin_mm": float(1000 * clearance.min()),
        "lift_mm": (rise.max(axis=0) * 1000).tolist(),
        "paired_lift_s": round(float(both.sum() * PERIOD), 3),
        "hold_samples": len(final),
    }


def execute(b, actions, hook=None):
    if actions.shape != (STEPS, 14) or not np.isfinite(actions).all():
        raise ValueError("invalid action sequence")
    change = abs(np.diff(np.vstack([b.command(), actions]).reshape(-1, 2, 7), axis=0))
    speed = float(np.max(change[:, :, :6] / SPEED))
    report = {"seed": b.seed, "layout": b.layout.tolist(), "peak_speed_fraction": speed}
    if speed > 1 + 1e-6:
        return report | {"success": False, "reason": "rate_limit"}, {}
    start_inside = bool(
        np.all(np.linalg.norm(b.start[:, :2] - b.layout[2:], axis=1) > 0.125)
    )
    poses = []
    states = []
    forces = []
    rises = []
    final = []
    clear = []
    off = []
    for j, action in enumerate(actions):
        b.mode = LABELS[j]
        poses.append(b.data.qpos.copy())
        states.append(b.state())
        try:
            b.step(action)
        except Collision as e:
            return report | {
                "success": False,
                "reason": "collision",
                "contact": list(e.args),
                "step": j,
            }, {}
        if hook:
            hook(b)
        d = b.data
        if not d.eq_active.all() or d.xfrc_applied.any() or d.qfrc_applied.any():
            raise ValueError("unexpected assistance or disabled linkage")
        forces.append(
            [
                [b.normal_load(pads, {b.blocks[k]}) for pads in b.fingers[i]]
                for i, k in enumerate(KEYS)
            ]
        )
        rises.append(d.xpos[b.part_ids, 2] - b.start[:, 2])
        if j >= STEPS - HOLD:
            final.append(frames(b))
            clear.append(np.min(d.xpos[b.heads, 2]) > 0.34)
            off.append(np.max(b.state()[6::7]) < 0.015)
    result = assess(
        np.array(final),
        np.array(forces),
        np.array(rises),
        np.array(off),
        np.array(clear),
        start_inside,
    )
    return report | result, {
        "seed": np.int64(b.seed),
        "timestamp": (np.arange(STEPS) * PERIOD).astype(np.float32),
        "qpos": np.stack(poses),
        "state": np.stack(states),
        "action": actions.astype(np.float32),
        "forces": np.array(forces),
        "rise": np.array(rises),
        "final": np.array(final),
        "end_qpos": b.data.qpos.copy(),
    }


def parallel(fn, jobs, workers):
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for i, result in enumerate(pool.map(fn, jobs), 1):
            print(i, result["seed"], result.get("reason", "ok"), flush=True)
            yield result


def save_arrays(file, arrays):
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(file)
    return digest(file)


def generate(seed, directory):
    b = InsertionBench(seed)
    result, trace = execute(b, expert(b))
    if result["success"]:
        result["sha256"] = save_arrays(directory / f"ik_{seed}.npz", trace)
    return result


def collect(workers):
    directory = FOLDER / "expert"
    rows = list(parallel(partial(generate, directory=directory), TRAIN, workers))
    write_json(OUT / "expert.json", rows)
    if not all(r["success"] for r in rows):
        raise RuntimeError("incomplete teaching set; inspect expert.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
    collect(p.parse_args().jobs)
