"""Isolate behavior cloning from rendering, simulation and the native writer."""

import hashlib

import numpy as np
import pytest

from assembly import fit_camera, fit_lerobot, fit_policy


def detect_fixture(image):
    return (image[0, :8, 0].astype(float).reshape(4, 2) - 128) / 4000


def episode(seed):
    """A known nonlinear policy with varying home angles and no privileged fields."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 256, (1, 8, 3), dtype=np.uint8)
    x = detect_fixture(frame)
    n = 11
    t = np.linspace(0, 1, n)
    state = rng.normal(0, 0.4, (n, 14)).astype(np.float32)
    state[:, 6::7] = rng.uniform(0, 1, (n, 2))
    action = np.empty_like(state)
    for arm, start in enumerate((0, 7)):
        sx, sy = x[arm]
        tx, ty = x[2 + arm]
        delta = np.array([sx, sy, tx, ty, 10 * sx * ty, 500 * tx**2 * sy])
        action[:, start : start + 6] = state[0, start : start + 6] + t[:, None] * delta
        action[:, start + 6] = 0.2 * (t > 0.3) + tx * t + 0.1
    return {
        "episode_index": seed,
        "seed": seed,
        "split": "train",
        "source": f"demo_{seed}.npz",
        "source_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
        "sha256": hashlib.sha256(action.tobytes()).hexdigest(),
        "timestamp": (np.arange(n) / 25).astype(np.float32),
        "rgb": frame[None],
        "action": action,
        "state": state,
    }


@pytest.fixture
def demos(monkeypatch):
    rows = [episode(i) for i in range(80)]

    def read(path, *, first_rgb_only):
        assert first_rgb_only and path.name == "lerobot"
        yield from rows

    monkeypatch.setattr(fit_lerobot, "read_episodes", read)
    monkeypatch.setattr(fit_camera, "detect", detect_fixture)
    return rows


def test_nonlinear_generalization_and_checkpoint(tmp_path, demos):
    path = tmp_path / "out" / "policy.npz"
    model = fit_policy.fit(tmp_path / "lerobot", path)
    restored = fit_policy.load(path)
    assert model.report == restored.report
    assert model.report["train_seeds"] == list(range(len(demos)))
    assert all(x["degree"] == 3 for x in model.report["cv"])
    for seed in range(100, 112):
        row = episode(seed)
        rgb, state = row["rgb"][0], row["state"][0]
        actual = restored(rgb, state)
        np.testing.assert_array_equal(actual, model.predict(detect_fixture(rgb), state))
        np.testing.assert_allclose(actual, row["action"], atol=3e-5)
        assert np.max(np.abs(model.blind(state) - row["action"])) > 1e-3
    with np.load(path, allow_pickle=False) as data:
        tampered = dict(data)
    tampered["weights"][0, 0, 0, 0] += 0.01
    np.savez(path, **tampered)
    with pytest.raises(ValueError, match="integrity"):
        fit_policy.load(path)


def test_first_observation_only_and_each_arm_uses_its_own_pixels(tmp_path, demos):
    path = tmp_path / "p.npz"
    model = fit_policy.fit(tmp_path / "lerobot", path)
    for row in demos:
        row["state"][1:, :6] += 0.4
    again = fit_policy.fit(tmp_path / "lerobot", path)
    np.testing.assert_array_equal(model.weights, again.weights)
    ep = episode(500)
    rgb, state = ep["rgb"][0], ep["state"][0]
    original = model(rgb, state)
    for index in range(8):
        altered = rgb.copy()
        altered[0, index, 0] ^= np.uint8(128)
        diff = (model(altered, state) - original).reshape(-1, 2, 7)
        arm = (index // 2) % 2
        assert np.max(abs(diff[:, arm])) > 1e-3
        assert not np.any(diff[:, 1 - arm])
    with pytest.raises(ValueError, match="frame"):
        model(rgb.astype(float), state)
    with pytest.raises(ValueError, match="finite"):
        model(rgb, ep["state"])
    with pytest.raises(ValueError, match="finite"):
        model.predict(np.full(8, np.nan), state)


@pytest.mark.parametrize(
    "bad", ["split", "seed", "time", "image", "action", "coverage"]
)
def test_no_invalid_training_or_overwrite(tmp_path, demos, bad):
    if bad == "split":
        demos[-1]["split"] = "test"
    elif bad == "seed":
        demos[-1]["seed"] = demos[0]["seed"]
    elif bad == "time":
        demos[-1]["timestamp"][4] += 0.001
    elif bad == "image":
        demos[-1]["rgb"] = demos[0]["rgb"]
    elif bad == "action":
        demos[-1]["action"][0, 13] = 1.01
    elif bad == "coverage":
        for row in demos:
            row["rgb"][0, 0, 3, 0] = 0
    destination = tmp_path / "p.npz"
    destination.write_bytes(b"previous model")
    with pytest.raises(ValueError):
        fit_policy.fit(tmp_path / "lerobot", destination)
    assert destination.read_bytes() == b"previous model"
