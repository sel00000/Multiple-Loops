"""Read-only audit of paired insertion demonstrations, learned actions and test rollouts."""

import argparse
import hashlib
import io
import json
from contextlib import ExitStack, contextmanager
from itertools import combinations_with_replacement, product
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation

from . import fit_camera, fit_env, fit_lerobot, fit_policy, fit_rollout
from .episodes import digest
from .fit_env import (
    DECK,
    EDGE,
    FOLDER,
    HEIGHT,
    INNER,
    OUT,
    PERIOD,
    STEPS,
    InsertionBench,
)
from .vision_rig import SPEED

# Pin the experiment independently of the training and evaluation entry points.
TRAIN = tuple(range(41000, 41096))
TEST = tuple(range(62000, 62050))
MODES = ("bc", "blind", "expert")
HOLD = 26


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_splits(train, trials):
    require(tuple(r["seed"] for r in train) == TRAIN, "training split mismatch")
    require(all(r["success"] for r in train), "failed teaching episode")
    index = {(r["mode"], r["seed"]): r for r in trials}
    require(
        len(index) == len(trials) and set(index) == set(product(MODES, TEST)),
        "missing, duplicated or unexpected evaluation",
    )
    layouts = {fit_env.layout(i).tobytes() for i in (*TRAIN, *TEST)}
    for row in [*train, *trials]:
        require(row["success"] is (row["reason"] == "success"), "inconsistent outcome")
        if row["reason"] == "vision":
            require(
                row["mode"] == "bc" and row["detail"], "unexpected perception failure"
            )
            continue
        require(
            np.array_equal(row["layout"], fit_env.layout(row["seed"])),
            "layout does not match seed",
        )
        if row["reason"] not in ("rate_limit", "collision"):
            failed = row["failures"]
            require(
                row["reason"] == (failed[0] if failed else "success"),
                "wrong failure order",
            )
            require(row["hold_samples"] == HOLD, "incomplete hold")
    require(len(layouts) == len(TRAIN) + len(TEST), "reused layout")
    return index


@contextmanager
def without_expert():
    """Reject attempts to call the expert, sample layout or solve IK during BC execution."""

    def blocked(*args, **kwargs):
        raise ValueError("privileged controller call")

    with ExitStack() as stack:
        for obj, name in (
            (fit_env, "expert"),
            (fit_rollout, "expert"),
            (fit_env, "layout"),
            (fit_env.Bench, "solve"),
            (fit_env.Bench, "solve_rotation"),
        ):
            stack.enter_context(patch.object(obj, name, blocked))
        yield


def check_fit(model, x, y):
    """Independently verify the ridge solution from the verified training observations."""
    mean, scale = x.mean(0), x.std(0)
    require(
        np.array_equal(mean, model.mean_features)
        and np.array_equal(scale, model.scale),
        "normalization mismatch",
    )
    require(
        np.allclose(
            model.blind(np.zeros(14)), y.mean(0).reshape(-1, 14), atol=1e-12, rtol=0
        ),
        "blind policy differs from training mean",
    )
    max_error = 0.0
    predictions = np.empty_like(y)
    for arm in (0, 1):
        choice = model.report["cv"][arm]
        d, ridge = choice["degree"], choice["ridge"]
        require((d, ridge) in fit_policy.OPTIONS, "unknown regularization")
        cols = [2 * arm, 2 * arm + 1, 2 * arm + 4, 2 * arm + 5]
        z = ((x - mean) / scale)[:, cols]
        columns, penalty = [np.ones(len(x))], [0.0]
        for order in range(1, d + 1):
            for term in combinations_with_replacement(range(4), order):
                columns.append(np.prod(z[:, term], axis=1))
                penalty.append(ridge * 100 ** (order - 1))
        phi = np.stack(columns, axis=1)
        weights = model.weights[arm].reshape(model.weights.shape[1], -1)
        require(not weights[len(columns) :].any(), "unexpected higher-order terms")
        w = weights[: len(columns)]
        pred = phi @ w
        predictions[:, :, arm] = pred.reshape(len(y), -1, 7)
        residual = pred - y[:, :, arm].reshape(len(y), -1)
        grad = phi.T @ residual / len(x) + np.array(penalty)[:, None] * w
        max_error = max(max_error, float(np.max(abs(grad))))
        require(
            np.max(abs(grad)) < 1e-10, "weights inconsistent with demonstration targets"
        )
    err = predictions - y
    stats = {
        "joint_rmse_rad": np.sqrt(np.mean(err[..., :6] ** 2)),
        "joint_max_rad": np.max(abs(err[..., :6])),
        "grip_rmse": np.sqrt(np.mean(err[..., 6] ** 2)),
    }
    for k, v in stats.items():
        require(abs(model.report["train"][k] - v) < 1e-11, "training error mismatch")
    return max_error


def check_trace(b, row, t):
    """Recover the encoders, lifts and final socket clearance from saved free joints."""
    m = b.model
    shapes = {
        "timestamp": (STEPS,),
        "qpos": (STEPS, m.nq),
        "end_qpos": (m.nq,),
        "state": (STEPS, 14),
        "action": (STEPS, 14),
        "forces": (STEPS, 2, 2),
        "rise": (STEPS, 2),
        "final": (HOLD, 2, 6),
    }
    require(t["seed"].item() == b.seed == row["seed"], "wrong trace seed")
    for name, shape in shapes.items():
        require(
            t[name].shape == shape and np.isfinite(t[name]).all(), f"invalid {name}"
        )
    require(
        np.array_equal(t["timestamp"], (np.arange(STEPS) / 25).astype("f")),
        "trace clock",
    )
    q = np.vstack((t["qpos"], t["end_qpos"]))
    require(np.array_equal(q[0], b.data.qpos), "initial physics state")
    closure = np.clip(q[:, b.driver_ids].mean(axis=2, keepdims=True) / 0.8, 0, 1)
    state = np.concatenate([q[:, b.qids], closure], axis=2).astype("f").reshape(-1, 14)
    require(np.array_equal(t["state"], state[:-1]), "encoder history")
    controls = np.vstack([b.command(), t["action"]]).reshape(-1, 2, 7)
    rate = np.max(abs(np.diff(controls[:, :, :6], axis=0)) / SPEED)
    require(
        rate <= 1 + 1e-6 and abs(row["peak_speed_fraction"] - rate) < 1e-10,
        "invalid command rate",
    )
    require(np.all((controls[..., 6] >= 0) & (controls[..., 6] <= 1)), "gripper limit")
    ids = m.jnt_qposadr[m.body_jntadr[b.part_ids]][:, None] + np.arange(7)
    parts = q[:, ids]
    rise = parts[1:, :, 2] - parts[0, :, 2]
    require(np.allclose(t["rise"], rise, atol=1e-12, rtol=0), "lift history")
    force = t["forces"]
    require((force >= 0).all(), "negative pad load")
    paired = np.all(rise >= 0.06, axis=1) & np.all(force > 0, axis=(1, 2))
    require(
        round(float(paired.sum() * PERIOD), 3) == row["paired_lift_s"],
        "paired lift history",
    )
    require(
        np.allclose(row["lift_mm"], 1000 * rise.max(axis=0), atol=1e-8, rtol=0),
        "peak lift",
    )
    pos, quat = parts[-HOLD:, :, :3], parts[-HOLD:, :, 3:]
    require(
        np.allclose(np.linalg.norm(quat, axis=-1), 1, rtol=0, atol=1e-9),
        "unit quaternion",
    )
    rot = Rotation.from_quat(quat.reshape(-1, 4), scalar_first=True)
    angle = np.rad2deg(rot.magnitude()).reshape(HOLD, 2)
    # Enumerate all rotated corners and the four points on the bottom face.
    corners = np.array(list(product((-EDGE / 2, EDGE / 2), repeat=3)))
    world = np.einsum("taij,kj->taki", rot.as_matrix().reshape(HOLD, 2, 3, 3), corners)
    world += pos[:, :, None, :]
    goal = b.layout[2:]
    margin = INNER / 2 - np.max(abs(world[..., :2] - goal[:, None]), axis=(2, 3))
    depth = DECK + HEIGHT - np.max(world[:, :, corners[:, 2] < 0, 2], axis=2)
    error = np.linalg.norm(pos[:, :, :2] - goal, axis=2)
    final = t["final"]
    require(
        np.allclose(
            final[:, :, :4],
            np.stack((error, angle, margin, depth), axis=-1),
            rtol=0,
            atol=1e-7,
        ),
        "socket geometry",
    )
    require(np.isin(final[..., 4:], (0.0, 1.0)).all(), "invalid support or motion flag")
    for k, v in (
        ("max_xy_mm", 1000 * error.max()),
        ("max_deg", angle.max()),
        ("min_margin_mm", 1000 * margin.min()),
        ("min_depth_mm", 1000 * depth.min()),
    ):
        require(abs(v - row[k]) < 1e-7, f"incorrect {k}")
    d = mj.MjData(m)
    clear = True
    for sample in q[-HOLD:]:
        d.qpos[:] = sample
        mj.mj_kinematics(m, d)
        clear &= d.xpos[b.heads, 2].min() > 0.34
    checks = (
        (
            "initial_overlap",
            np.all(np.linalg.norm(parts[0, :, :2] - goal, axis=1) > 0.125),
        ),
        ("no_paired_lift", paired.any()),
        (
            "not_released",
            clear and state[-HOLD:, 6::7].max() < 0.015 and not force[-HOLD:].any(),
        ),
        ("position", error.max() <= 0.0015),
        ("rotation", angle.max() <= 1.0),
        ("rim_overlap", margin.min() >= 0),
        ("not_seated", depth.min() >= 0.0175 and final[..., 4].all()),
        ("motion", final[..., 5].all()),
    )
    require(
        [k for k, ok in checks if not ok] == row["failures"],
        "incorrect success criteria",
    )


def replay(b, row, actions, stored=None, pixels=None):
    """Step a fresh simulation, without restoring recorded joint or object poses."""

    def check_camera(rig):
        step = round(rig.data.time / PERIOD)
        if pixels and step in pixels:
            require(
                np.array_equal(fit_camera.render(rig), pixels[step]),
                f"image mismatch {step}",
            )

    check_camera(b)
    result, trace = fit_rollout.execute(b, actions, hook=check_camera)
    for key, value in result.items():
        require(row[key] == value, f"replayed {key} differs at {b.seed}")
    if stored is not None:
        require(trace and set(trace).issubset(stored), "missing replay fields")
        for k, v in trace.items():
            require(np.array_equal(stored[k], v), f"replayed {k} differs at {b.seed}")


def _pixels(dataset):
    indices = (0, STEPS // 2, STEPS - 1)
    table = pq.read_table(
        dataset / "data",
        filters=[("episode_index", "=", 0), ("frame_index", "in", indices)],
        columns=["frame_index", fit_lerobot.RGB],
    )
    frames = {}
    for row in table.to_pylist():
        with Image.open(io.BytesIO(row[fit_lerobot.RGB]["bytes"])) as im:
            frames[row["frame_index"]] = np.asarray(im)
    require(
        len(table) == len(indices) and set(frames) == set(indices),
        "missing RGB samples",
    )
    return frames


def _trace(path, row, b):
    require(row["sha256"] == digest(path), f"trace hash mismatch {path.name}")
    with np.load(path, allow_pickle=False) as data:
        t = dict(data)
    check_trace(b, row, t)
    return t


def _training(dataset, runs, results, train, model):
    report = model.report
    captured = read(results / "capture.json")
    verified = read(dataset / "meta/verification.json")
    require(
        read(results / "lerobot.json") == verified
        and digest(dataset / fit_lerobot.MANIFEST) == verified["sha256"]
        and verified["frames_verified"] == report["frames"] == len(TRAIN) * STEPS
        and verified["episodes"] == report["episodes"] == len(TRAIN)
        and verified["fps"] == report["fps"] == 25
        and report["steps"] == STEPS
        and tuple(report["train_seeds"]) == TRAIN,
        "training metadata mismatch",
    )
    x, y, images = [], [], set()
    episodes = fit_lerobot.read_episodes(dataset, first_rgb_only=True)
    for row, snap, demo, ep in zip(
        train, captured, report["demonstrations"], episodes, strict=True
    ):
        seed = row["seed"]
        require(
            seed == ep["seed"] == snap["seed"]
            and snap["sha256"] == ep["source_sha256"]
            and ep["split"] == "train"
            and ep["source"] == f"head_{seed}.npz",
            "training source",
        )
        rgb = ep["rgb"][0]
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        require(
            sha not in images
            and demo["initial_rgb_sha256"] == sha
            and all(
                ep[k] == demo[k]
                for k in ("source", "source_sha256", "seed", "episode_index", "sha256")
            ),
            "policy provenance",
        )
        images.add(sha)
        b = InsertionBench(seed)
        t = _trace(runs / f"expert/ik_{seed}.npz", row, b)
        for k in ("state", "timestamp", "action"):
            require(
                np.array_equal(t[k], ep[k]),
                f"LeRobot {k} differs from demonstration {seed}",
            )
        if seed == TRAIN[0]:
            replay(b, row, ep["action"], t, _pixels(dataset))
        x.append(fit_camera.detect(rgb).reshape(8))
        targets = ep["action"].astype(float).reshape(STEPS, 2, 7)
        targets[:, :, :6] -= ep["state"][0].reshape(2, 7)[:, :6]
        y.append(targets)
    return images, check_fit(model, np.stack(x), np.stack(y))


def _evaluation(runs, model, trials, images):
    complete, replays = 0, []
    for seed in TEST:
        row = trials["bc", seed]
        b = InsertionBench(seed)
        rgb = fit_camera.render(b)
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        require(sha not in images, "reused test image")
        images.add(sha)
        with without_expert():
            if row["reason"] == "vision":
                try:
                    fit_camera.detect(rgb)
                except ValueError as exc:
                    require(str(exc) == row["detail"], "perception failure mismatch")
                    continue
                raise ValueError("unreproducible perception failure")
            actions = model(rgb, b.state()).astype(np.float32)
            error = np.linalg.norm(fit_camera.detect(rgb) - b.layout, axis=1).max()
            require(
                row["initial_rgb_sha256"] == sha
                and abs(1000 * error - row["camera_mm"]) < 1e-9,
                "test camera mismatch",
            )
            if row["reason"] in ("collision", "rate_limit"):
                replay(b, row, actions)
                continue
            t = _trace(runs / f"bc/bc_{seed}.npz", row, b)
            require(
                np.array_equal(actions, t["action"]),
                "learned actions differ from execution",
            )
            complete += 1
            if complete == 1:
                replay(b, row, actions, t)
                replays.append(seed)
    require(complete > 0, "no complete learned rollout")
    b = InsertionBench(TEST[0])
    with without_expert():
        replay(b, trials["blind", b.seed], model.blind(b.state()).astype(np.float32))
    b = InsertionBench(TEST[0])
    replay(b, trials["expert", b.seed], fit_env.expert(b))
    return complete, replays


def audit(runs=FOLDER, results=OUT, dataset=None, checkpoint=None):
    """Recompute consistency and sample physics without writing to the experiment."""
    runs, results = Path(runs), Path(results)
    dataset = Path(dataset) if dataset else runs / "lerobot"
    checkpoint = Path(checkpoint) if checkpoint else results / "policy.npz"
    train = read(results / "expert.json")
    trials = check_splits(train, read(results / "trials.json"))
    summary = read(results / "summary.json")
    sha = digest(checkpoint)
    model = fit_policy.load(checkpoint)
    require(
        read(results / "train.json") == model.report | {"checkpoint_sha256": sha}
        and summary["checkpoint_sha256"] == sha,
        "checkpoint reference",
    )
    for mode in MODES:
        count = sum(trials[mode, s]["success"] for s in TEST)
        require(
            summary[mode]["n"] == len(TEST)
            and summary[mode]["ok"] == count
            and summary[mode]["rate"] == count / len(TEST),
            "incorrect success rate",
        )
    images, error = _training(dataset, runs, results, train, model)
    complete, replays = _evaluation(runs, model, trials, images)
    require(sha == digest(checkpoint), "checkpoint changed during verification")
    return {
        "verified": True,
        "checkpoint_sha256": sha,
        "train_episodes": len(TRAIN),
        "train_frames": len(TRAIN) * STEPS,
        "test_layouts": len(TEST),
        "test_runs": len(trials),
        "bc_traces": complete,
        "ridge_max_gradient": error,
        "train_rendered_frames": 3,
        "test_rendered_frames": len(TEST),
        "physics_replay": {
            "train": [TRAIN[0]],
            "bc": replays,
            "blind": [TEST[0]],
            "expert": [TEST[0]],
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=FOLDER)
    p.add_argument("--results", type=Path, default=OUT)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args(argv)
    try:
        print(json.dumps(audit(**vars(args)), allow_nan=False))
    finally:
        fit_camera.close()


if __name__ == "__main__":
    main()
