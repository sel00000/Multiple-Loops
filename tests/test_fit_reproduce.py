"""Reproduction compares individual trials and keeps scored artifacts intact."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from assembly import fit_collect, fit_eval, fit_registration
from assembly import fit_reproduce as run


def examples(full):
    passed = {"success": True, "reason": "success", "max_xy_mm": 0.25}
    rows = []
    ref = []
    for seed, mode in run.inventory(full):
        if mode == "registration":
            continue
        r = dict(passed, seed=seed, mode=mode, initial_rgb_sha256="a")
        if mode == "aligned":
            r.update(detected_shift_px=[1, 0], initial_rgb_sha256="b")
        else:
            ref.append(r | {"sha256": "trace"})
        rows.append(r)
    pairs = (
        [
            {"seed": seed, "original": passed, "registered": passed}
            for seed in fit_registration.SEEDS
        ]
        if full
        else []
    )
    return rows, pairs, ref


@pytest.mark.parametrize(("full", "count"), [(False, 6), (True, 228)])
def test_every_case_counted_and_comparisons_are_per_trial(full, count):
    rows, pairs, ref = examples(full)
    assert len(rows) + 2 * len(pairs) == count
    assert run.compare(rows[::-1], pairs, ref, pairs, full) == ([], [])
    with pytest.raises(ValueError, match="duplicate"):
        run.compare(rows[:-1] + [rows[0]], pairs, ref, pairs, full)
    with pytest.raises(ValueError, match="duplicate reference"):
        run.compare(rows, pairs, ref + [ref[0]], pairs, full)
    rows[0]["max_xy_mm"] = 0.26
    rows[1].update(success=False, reason="position")
    rows[-1]["detected_shift_px"] = [0, 1]
    changed, different = run.compare(rows, pairs, ref, pairs, full)
    assert changed == [[62000, "blind"]]
    assert different == [[62000, "bc"], [62000, "blind"], [rows[-1]["seed"], "aligned"]]
    if full:
        with pytest.raises(ValueError, match="registration split"):
            run.compare(rows, pairs[:-1], ref, pairs, full)
        cases = pairs.copy()
        cases[0] = cases[0] | {"registered": {"success": False, "reason": "vision"}}
        changed, different = run.compare(rows, cases, ref, pairs, full)
        assert changed[-1] == [63000, "registered"]
        assert different[-1] == [63000, "registration"]


def test_partial_dataset_must_not_replace_published_weights(tmp_path, monkeypatch):
    target = tmp_path / "policy.npz"
    target.write_bytes(b"unchanged")
    monkeypatch.setattr(fit_eval, "POLICY", target)
    partial = SimpleNamespace(
        report={"train_seeds": fit_eval.TRAIN[:8]}, steps=fit_eval.STEPS
    )
    monkeypatch.setattr(fit_eval.fit_policy, "fit", lambda path: partial)
    with pytest.raises(ValueError, match="training corpus"):
        fit_eval.train(tmp_path)
    monkeypatch.setattr(sys, "argv", ["test", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as caught:
        run.main()
    assert caught.value.code == 2
    assert target.read_bytes() == b"unchanged"


def test_reference_image_must_belong_to_selected_training_set(tmp_path):
    frame = np.zeros((192, 256, 3), dtype=np.uint8)
    Image.fromarray(frame).save(tmp_path / "start.png")
    model = fit_eval.policy()
    with pytest.raises(ValueError, match="training frame"):
        fit_registration.reference_image(model, checkpoint=tmp_path / "policy.npz")
    (tmp_path / "start.png").write_bytes(fit_registration.REFERENCE.read_bytes())
    np.testing.assert_array_equal(
        fit_registration.reference_image(model, checkpoint=tmp_path / "policy.npz"),
        fit_registration.reference_image(model),
    )


def test_regeneration_requires_independent_intact_trace_and_matching_count(
    tmp_path, monkeypatch
):
    for n, jobs in [(0, 1), (97, 1), (8, 0)]:
        with pytest.raises(ValueError, match="invalid number"):
            fit_collect.regenerate(tmp_path, n, jobs, "both", False)
    with pytest.raises(ValueError, match="separate"):
        fit_collect.regenerate(fit_collect.FOLDER / "expert", 1, 1, "render", True)
    with pytest.raises(ValueError, match="before export"):
        fit_collect.regenerate(tmp_path, 1, 1, "export", False)
    (tmp_path / "expert").mkdir()
    src = tmp_path / "expert" / "ik_41000.npz"
    src.write_bytes(b"saved trace")
    record = [{"seed": 41000, "success": True, "sha256": fit_collect.digest(src)}]
    (tmp_path / "expert.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="original"):
        fit_collect.regenerate(tmp_path, 2, 1, "render", True)
    with pytest.raises(ValueError, match="new folder"):
        fit_collect.regenerate(tmp_path, 1, 1, "render", False)
    calls = []
    monkeypatch.setattr(
        fit_collect, "render", lambda *a, **kw: calls.append(kw["seeds"])
    )
    fit_collect.regenerate(tmp_path, 1, 1, "render", True)
    assert calls == [(41000,)]
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified"):
        fit_collect.regenerate(tmp_path, 1, 1, "render", True)
    assert src.read_bytes() == b"changed"
