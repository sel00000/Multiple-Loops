from types import SimpleNamespace

import numpy as np

from assembly import fit_collect as collect


def test_resume_checks_source_and_completed_rgb_before_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "FOLDER", tmp_path)
    monkeypatch.setattr(collect, "STEPS", 1)
    (tmp_path / "expert").mkdir()
    src = tmp_path / "expert/ik_9.npz"

    def source(value):
        np.savez(
            src,
            seed=9,
            timestamp=[0.0],
            action=np.full((1, 14), value),
            state=np.zeros((1, 14)),
            qpos=np.zeros((1, 1)),
        )
        return {"seed": 9, "success": True, "sha256": collect.digest(src)}

    calls = []

    def bench(seed):
        calls.append(seed)
        return SimpleNamespace(
            data=SimpleNamespace(qpos=np.zeros(1)),
            model=None,
            state=lambda: np.zeros(14),
        )

    monkeypatch.setattr(collect, "InsertionBench", bench)
    monkeypatch.setattr(collect.mj, "mj_fwdPosition", lambda m, d: None)
    monkeypatch.setattr(
        collect.fit_camera, "render", lambda b: np.zeros((192, 256, 3), np.uint8)
    )
    row = source(0.0)
    first = collect.images(row, tmp_path)
    assert collect.images(row, tmp_path, resume=True) == first
    assert calls == [9]
    (tmp_path / "head_9.npz").write_bytes(b"truncated")
    assert collect.images(row, tmp_path, resume=True) == first
    assert collect.images(source(1.0), tmp_path, resume=True) != first
    assert calls == [9, 9, 9]
    (tmp_path / "head_9.json").write_text("{")
    prior_calls = len(calls)
    collect.images(source(1.0), tmp_path, resume=True)
    assert len(calls) == prior_calls + 1
