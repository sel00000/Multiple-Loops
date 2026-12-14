"""Offline checks for the pinned p1 model, data and replay evidence."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fetch_p1 as fetch


ROOT = Path(__file__).resolve().parents[1]


def manifest():
    return json.loads((ROOT / "release/p1.json").read_bytes())


def test_runtime_and_data_are_separate(tmp_path):
    root = tmp_path / "p1"
    lock = manifest()
    runtime = fetch.plan(root, lock, [])
    assert {p.name for _, p, _ in runtime} == {"unified.npz", "unified.json"}
    jobs = fetch.plan(root, lock, ["all"])
    assert len(jobs) == len(lock["files"]) == 399
    assert all(ref == lock["revisions"][r["type"]] for r, _, ref in jobs)
    clips = {p.name: r["sha256"] for r, p, _ in jobs if p.parent == tmp_path / "task"}
    archived = json.loads((ROOT / "results/autonomy/suite/report.json").read_bytes())
    assert clips == {c["file"]: c["sha256"] for c in archived["clips"].values()}


@pytest.mark.parametrize("bad", ["task/../p1/a.mp4", "runs/autonomy/../../x", "C:/x", "/tmp/x"])
def test_bad_manifest_paths(tmp_path, bad):
    config = manifest()
    config["files"][0]["path"] = bad
    with pytest.raises(ValueError):
        fetch.plan(tmp_path, config, [])


def test_download_without_replacing_local_data(tmp_path, monkeypatch):
    source = tmp_path / "download"
    source.write_bytes(b"known")
    sdk = SimpleNamespace(hf_hub_download=lambda *a, **kw: str(source))
    monkeypatch.setitem(sys.modules, "huggingface_hub", sdk)
    row, target, revision = fetch.plan(tmp_path, manifest(), [])[0]
    row.update(bytes=5, sha256=hashlib.sha256(b"known").hexdigest())
    job = row, target, revision
    fetch.restore(job)
    target.write_bytes(b"local")
    with pytest.raises(FileExistsError):
        fetch.restore(job)
    assert target.read_bytes() == b"local"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch.verify(target, row)
    target.unlink()
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch.restore(job)
    assert not target.exists()


def test_gallery_matches_unassisted_results():
    raw = json.loads((ROOT / "results/autonomy/friction.json").read_bytes())
    rows = {r["code"]: r for r in raw["rows"] if r["index"] == 39205}
    assert len(rows) == 26
    for code, row in rows.items():
        folder = ROOT / "docs/tasks" / code
        evidence = json.loads((folder / "trial.json").read_bytes())
        assert evidence["result"] == row
        assert row["welds"] == 0
        assert row["model_sha256"] == raw["model"]
        assert set(evidence["sha256"]) == {"run.webp", "start.jpg", "end.jpg"}
        for file, digest in evidence["sha256"].items():
            assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == digest
