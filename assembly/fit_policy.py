"""Imitate paired insertion from the first RGB observation and robot encoders.

Each arm sees its own source and socket. For each tick, regress six joint
displacements from the observed starting pose and one absolute jaw command.
The coefficients, including the timing of grasp and release, come entirely
from LeRobot actions. Execution is open loop after the first observation.
"""

import hashlib
import json
from itertools import combinations_with_replacement
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

VERSION = "a0912_v_2f85_rgb_bc_1"
FPS = 25
# Image coordinates arrive in the order red, blue, red socket, blue socket.
INPUTS = np.array([[0, 1, 4, 5], [2, 3, 6, 7]])
TERMS = tuple(
    term for d in (1, 2, 3) for term in combinations_with_replacement(range(4), d)
)
DEGREE = np.array([0, *(len(term) for term in TERMS)])
OPTIONS = ((1, 1e-6), (2, 1e-6), (2, 1e-4), (3, 1e-8), (3, 1e-6), (3, 1e-4))


def _layout(rgb):
    from .fit_camera import detect

    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected one uint8 HWC RGB frame")
    return _features(detect(rgb))


def _features(values):
    x = np.asarray(values, dtype=np.float64)
    if x.shape not in ((4, 2), (8,)) or not np.isfinite(x).all():
        raise ValueError("expected four finite XY detections")
    return x.reshape(8)


def _check_vectors(a, shape):
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite vectors of shape {shape}")
    if np.any((a[..., 6::7] < 0) | (a[..., 6::7] > 1)):
        raise ValueError("invalid gripper fraction")


def _examples(dataset):
    from .fit_lerobot import read_episodes

    x, y, provenance = [], [], []
    seeds, images = set(), set()
    steps = None
    for i, ep in enumerate(read_episodes(Path(dataset), first_rgb_only=True)):
        if ep["split"] != "train" or ep["episode_index"] != i:
            raise ValueError("expected ordered LeRobot train episodes")
        if ep.get("seed") is None:
            raise ValueError("missing training seed")
        seed = int(ep["seed"])
        frame = ep["rgb"][0]
        fingerprint = hashlib.sha256(frame.tobytes()).hexdigest()
        if seed in seeds or fingerprint in images:
            raise ValueError("duplicate training seed or initial image")
        seeds.add(seed)
        images.add(fingerprint)
        action = np.asarray(ep["action"], dtype=np.float64)
        state = np.asarray(ep["state"], dtype=np.float64)
        if steps is None:
            steps = len(action)
        if (
            steps < 2
            or np.shape(ep["timestamp"]) != (steps,)
            or not np.allclose(
                ep["timestamp"], np.arange(steps) / FPS, rtol=0, atol=1e-6
            )
        ):
            raise ValueError("inconsistent episode length or 25 Hz clock")
        _check_vectors(action, (steps, 14))
        _check_vectors(state, (steps, 14))
        x.append(_layout(frame))
        targets = action.reshape(steps, 2, 7).copy()
        targets[..., :6] -= state[0].reshape(2, 7)[:, :6]
        y.append(targets)
        provenance.append(
            {
                "episode_index": i,
                "seed": seed,
                "source": ep["source"],
                "source_sha256": ep["source_sha256"],
                "sha256": ep["sha256"],
                "initial_rgb_sha256": fingerprint,
            }
        )
    if len(x) < 8:
        raise ValueError("insufficient training episodes for cross-validation")
    x = np.stack(x)
    for cols in INPUTS:
        if np.linalg.matrix_rank(x[:, cols] - x[:, cols].mean(0)) != 4:
            raise ValueError("source and socket locations lack independent variation")
    return x, np.stack(y), provenance


def _basis(x):
    return np.column_stack(
        [np.ones(len(x)), *(x[:, term].prod(axis=1) for term in TERMS)]
    )


def _projection(phi, degree, ridge):
    # Minimise mean squared error plus ridge * 100**(d-1) * ||W_d||².
    # Higher-order curvature is more sensitive to image noise. No intercept penalty.
    orders = DEGREE[DEGREE <= degree]
    design = phi[:, : len(orders)]
    penalty = np.where(orders == 0, 0.0, 100.0 ** (orders - 1))
    gram = design.T @ design + len(design) * ridge * np.diag(penalty)
    return np.linalg.solve(gram, design.T)


def _errors(err):
    q = err[..., :6]
    return {
        "joint_rmse_rad": float(np.sqrt(np.mean(q**2))),
        "joint_max_rad": float(np.max(np.abs(q))),
        "grip_rmse": float(np.sqrt(np.mean(err[..., 6] ** 2))),
    }


def _select(x, y, folds):
    """Five-fold training-only model selection. No ticks shared across folds."""
    pred = np.empty((len(OPTIONS), *y.shape))
    for valid in folds:
        train = np.ones(len(x), dtype=bool)
        train[valid] = False
        scale = x[train].std(axis=0)
        if (scale < 1e-9).any():
            raise ValueError("insufficient training fold coverage")
        phi = _basis((x - x[train].mean(0)) / scale)
        target = y[train].reshape(train.sum(), -1)
        for i, params in enumerate(OPTIONS):
            proj = _projection(phi[train], *params)
            values = phi[valid, : len(proj)] @ proj @ target
            pred[i, valid] = values.reshape(len(valid), *y.shape[1:])
    error = pred - y
    best = int(np.argmin(np.mean(error**2, axis=(1, 2, 3))))
    degree, ridge = OPTIONS[best]
    return {
        "degree": degree,
        "ridge": ridge,
        "selection_error": _errors(error[best]),
        "linear_error": _errors(error[0]),
    }


def _digest(report, arrays):
    h = hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode())
    for arr in arrays:
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


class Policy:
    def __init__(self, report, mean, scale, weights, blind):
        self.report = report
        self.steps = report["steps"]
        self.mean_features = mean
        self.scale = scale
        self.weights = weights
        self._blind = blind
        if (
            report["format"] != VERSION
            or report["fps"] != FPS
            or self.steps < 2
            or mean.shape != (8,)
            or scale.shape != (8,)
            or (scale <= 0).any()
            or weights.shape != (2, len(DEGREE), self.steps, 7)
            or blind.shape != (self.steps, 2, 7)
            or not all(np.isfinite(a).all() for a in (mean, scale, weights, blind))
        ):
            raise ValueError("invalid policy checkpoint")

    def _absolute(self, trajectory, state0):
        state = np.asarray(state0, dtype=np.float64)
        _check_vectors(state, (14,))
        out = trajectory.copy()
        out[..., :6] += state.reshape(2, 7)[:, :6]
        out[..., 6] = np.clip(out[..., 6], 0, 1)
        out = out.reshape(self.steps, 14)
        _check_vectors(out, (self.steps, 14))
        return out

    def predict(self, features, state0):
        """Use the same visual policy with explicit detections for diagnostic ablations."""
        z = (_features(features) - self.mean_features) / self.scale
        trajectory = np.einsum("ak,aktj->taj", _basis(z[INPUTS]), self.weights)
        return self._absolute(trajectory, state0)

    def __call__(self, rgb, state0):
        return self.predict(_layout(rgb), state0)

    def blind(self, state0):
        """Matched baseline learned from the same actions with all image features omitted."""
        return self._absolute(self._blind, state0)

    def save(self, checkpoint):
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "mean": self.mean_features,
            "scale": self.scale,
            "weights": self.weights,
            "blind": self._blind,
        }
        with TemporaryDirectory(dir=path.parent) as staging:
            temp = Path(staging) / "policy.npz"
            np.savez_compressed(
                temp,
                report=json.dumps(self.report, sort_keys=True, allow_nan=False),
                sha256=_digest(self.report, arrays.values()),
                **arrays,
            )
            temp.replace(path)


def fit(dataset, checkpoint=None):
    """Fit from LeRobot and optionally save the resulting NumPy checkpoint."""
    x, y, provenance = _examples(dataset)
    n, steps = y.shape[:2]
    folds = np.array_split(np.random.default_rng(0).permutation(n), 5)
    mean, scale = x.mean(0), x.std(0)
    weights = np.zeros((2, len(DEGREE), steps, 7))
    train = np.empty_like(y)
    cv = []
    for arm, cols in enumerate(INPUTS):
        arm_y = y[:, :, arm]
        choice = _select(x[:, cols], arm_y, folds)
        cv.append(choice)
        phi = _basis(((x - mean) / scale)[:, cols])
        proj = _projection(phi, choice["degree"], choice["ridge"])
        w = proj @ arm_y.reshape(n, -1)
        weights[arm, : len(proj)] = w.reshape(len(proj), steps, 7)
        train[:, :, arm] = (phi[:, : len(proj)] @ w).reshape(arm_y.shape)
    report = {
        "format": VERSION,
        "dataset": "LeRobot v3.0",
        "policy": "time-indexed polynomial ridge behavior cloning",
        "fps": FPS,
        "steps": steps,
        "frames": steps * n,
        "episodes": n,
        "train_seeds": [ep["seed"] for ep in provenance],
        "train": _errors(train - y),
        "cv": cv,
        "demonstrations": provenance,
    }
    policy = Policy(report, mean, scale, weights, y.mean(0))
    if checkpoint is not None:
        policy.save(checkpoint)
    return policy


def load(checkpoint):
    with np.load(checkpoint, allow_pickle=False) as data:
        report = json.loads(str(data["report"]))
        arrays = [data[name] for name in ("mean", "scale", "weights", "blind")]
        if str(data["sha256"]) != _digest(report, arrays):
            raise ValueError("policy checkpoint integrity mismatch")
    return Policy(report, *arrays)
