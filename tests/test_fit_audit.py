"""Counterexamples for the read-only insertion audit, including a real MuJoCo replay."""

import numpy as np
import pytest

from assembly import fit_audit as audit
from assembly import fit_camera, fit_env, fit_policy, fit_rollout


def test_frozen_splits_and_paired_layouts():
    def good(i):
        return {
            "seed": i,
            "layout": fit_env.layout(i).tolist(),
            "failures": [],
            "reason": "success",
            "success": True,
            "hold_samples": 26,
        }

    train = [good(i) for i in audit.TRAIN]
    runs = [good(i) | {"mode": m} for i in audit.TEST for m in audit.MODES]
    assert len(audit.check_splits(train, runs)) == 150
    with pytest.raises(ValueError, match="training split"):
        audit.check_splits([*train[:-1], runs[0]], runs)
    with pytest.raises(ValueError, match="duplicated"):
        audit.check_splits(train, [*runs[:-1], runs[0]])
    with pytest.raises(ValueError, match="layout"):
        audit.check_splits(
            train, [*runs[:-1], runs[-1] | {"layout": train[0]["layout"]}]
        )
    with pytest.raises(ValueError, match="outcome"):
        audit.check_splits(train, [*runs[:-1], runs[-1] | {"success": False}])


def test_no_solver_or_privileged_layout_during_deployment():
    rig = fit_env.InsertionBench(41000)
    solver = fit_env.Bench.solve
    with audit.without_expert():
        for fn in (
            fit_env.expert,
            fit_rollout.expert,
            rig.solve,
            rig.solve_rotation,
            fit_env.layout,
        ):
            with pytest.raises(ValueError, match="privileged"):
                fn(rig)
    assert fit_env.Bench.solve is solver


def test_coefficient_provenance_despite_resaved_checkpoint(monkeypatch, tmp_path):
    rng = np.random.default_rng(97)
    x = rng.normal(size=(48, 8))
    y = rng.uniform(-1, 1, size=(48, 17, 2, 7))
    y[..., 6] = 0.4
    provenance = [{"seed": i} for i in range(len(x))]
    monkeypatch.setattr(fit_policy, "_examples", lambda folder: (x, y, provenance))
    path = tmp_path / "p.npz"
    policy = fit_policy.fit(tmp_path, path)
    assert audit.check_fit(policy, x, y) < 1e-10
    policy.weights[0, 0, 0, 0] += 0.001
    policy.save(path)
    with pytest.raises(ValueError, match="weights"):
        audit.check_fit(fit_policy.load(path), x, y)


def test_physics_replay_and_trace_tampering():
    seed = audit.TRAIN[0]
    bench = fit_env.InsertionBench(seed)
    pixels = {0: fit_camera.render(bench)}
    mid = fit_env.STEPS // 2

    def observe(rig):
        if round(rig.data.time / fit_env.PERIOD) == mid:
            pixels[mid] = fit_camera.render(rig)

    row, t = fit_rollout.execute(bench, fit_env.expert(bench), observe)
    assert row["success"] and mid in pixels
    fresh = fit_env.InsertionBench(seed)
    audit.check_trace(fresh, row, t)
    for key, value, message in (
        ("state", np.roll(t["state"], 1, axis=0), "encoder history"),
        ("rise", t["rise"] + 0.0001, "lift history"),
        ("forces", np.zeros_like(t["forces"]), "paired lift"),
        ("final", t["final"] + 0.001, "socket geometry"),
    ):
        with pytest.raises(ValueError, match=message):
            audit.check_trace(fresh, row, t | {key: value})
    try:
        pixels[0][0, 0, 0] ^= 1
        with pytest.raises(ValueError, match="image mismatch"):
            audit.replay(fresh, row, t["action"], t, pixels)
        pixels[0][0, 0, 0] ^= 1
        with audit.without_expert():
            audit.replay(fresh, row, t["action"], t, pixels)
    finally:
        fit_camera.close()
