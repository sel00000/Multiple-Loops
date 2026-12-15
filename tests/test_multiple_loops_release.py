"""Offline checks for the pinned Multiple Loops model, data and replay evidence."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import fetch_multiple_loops as fetch


ROOT = Path(__file__).resolve().parents[1]


def manifest():
    return json.loads((ROOT / "release/multiple-loops.json").read_bytes())


def test_runtime_and_data_are_separate(tmp_path):
    root = tmp_path / "Multiple-Loops"
    lock = manifest()
    runtime = fetch.plan(root, lock, [])
    assert {p.name for _, p, _ in runtime} == {"unified.npz", "unified.json"}
    jobs = fetch.plan(root, lock, ["all"])
    assert len(jobs) == len(lock["files"]) == 373
    assert all(ref == lock["revisions"][r["type"]] for r, _, ref in jobs)
    assert all("task/" not in r["path"] for r, _, _ in jobs)
    archived = json.loads((ROOT / "results/autonomy/suite/report.json").read_bytes())
    assert len(archived["cases"]) == 26
    assert all(set(c) == {"title", "scored"} for c in archived["cases"].values())


@pytest.mark.parametrize("bad", ["task/../Multiple-Loops/a.mp4", "runs/autonomy/../../x", "C:/x", "/tmp/x"])
def test_bad_manifest_paths(tmp_path, bad):
    config = manifest()
    config["files"][0]["path"] = bad
    with pytest.raises(ValueError):
        fetch.plan(tmp_path, config, [])


def test_download_without_replacing_local_data(tmp_path, monkeypatch):
    source = tmp_path / "download"
    source.write_bytes(b"known")
    row, target, revision = fetch.plan(tmp_path, manifest(), [])[0]
    row.update(bytes=5, sha256=hashlib.sha256(b"known").hexdigest())

    def download(repo_id, filename, *, repo_type, revision, token=None):
        assert (repo_id, filename, repo_type) == (fetch.REPO, row["path"], row["type"])
        assert revision == manifest()["revisions"][repo_type]
        assert token is None
        return str(source)

    sdk = SimpleNamespace(hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", sdk)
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


def test_pinned_sources_and_no_implicit_download(tmp_path, monkeypatch):
    root = tmp_path / "Multiple-Loops"
    release = root / "release"
    release.mkdir(parents=True)
    lock = json.loads((ROOT / "release/vla.json").read_bytes())
    sources = fetch.source_plan(root, lock)
    assert {repo: len(files) for (repo, _), files in sources.items()} == {
        "jhz1192/PocketDP3": 39, "dexmal/opendm": 46
    }
    paths = {p.relative_to(tmp_path).as_posix() for group in sources.values() for p in group}
    assert "VLA/VLA-opendm-main/opendm/model/dm05/dm05_arch.py" in paths
    assert any(p.endswith("/pocket_diffusion_policy_3d/policy/pocket_dp3.py") for p in paths)
    (release / "vla.json").write_text(json.dumps(lock))
    (release / "multiple-loops.json").write_text(json.dumps(manifest()))
    monkeypatch.setattr(fetch, "ROOT", root)
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setattr(fetch, "restore", lambda job: pytest.fail("unexpected Hub download"))
    monkeypatch.setattr(sys, "argv", ["fetch_multiple_loops.py", "--check", "legacy"])
    with pytest.raises(ValueError, match="Missing file.*VLA/"):
        fetch.main()
    # The default restore only needs the runtime weights, even with no VLA manifest.
    (release / "vla.json").unlink()
    monkeypatch.setattr(sys, "argv", ["fetch_multiple_loops.py", "--check"])
    with pytest.raises(ValueError, match="Missing file.*unified"):
        fetch.main()


def test_source_path_validation(tmp_path):
    root = tmp_path / "Multiple-Loops"
    lock = json.loads((ROOT / "release/vla.json").read_bytes())
    files = lock["dexmal/opendm"]["files"]
    files[0] = {**files[0], "path": "../elsewhere"}
    with pytest.raises(ValueError, match="Invalid VLA"):
        fetch.source_plan(root, lock)
    files[0] = files[1]
    with pytest.raises(ValueError, match="Invalid VLA"):
        fetch.source_plan(root, lock)
    (tmp_path / "VLA").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Invalid VLA"):
        fetch.source_plan(root, json.loads((ROOT / "release/vla.json").read_bytes()))


def test_source_archive_integrity_and_no_overwrite(tmp_path, monkeypatch):
    import io
    import zipfile

    repo, revision = "dexmal/opendm", "b" * 40
    files = {}
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, body in [("opendm/__init__.py", b""), ("opendm/model.py", b"source")]:
            archive.writestr(f"opendm-{revision}/{name}", body)
            files[tmp_path / name] = dict(
                path=name, sha256=hashlib.sha256(body).hexdigest(), bytes=len(body)
            )
        archive.writestr(f"opendm-{revision}/../unlisted.py", b"ignored")

    def download(url, timeout):
        assert url == f"https://codeload.github.com/{repo}/zip/{revision}"
        return io.BytesIO(data.getvalue())

    monkeypatch.setattr(fetch, "urlopen", download)
    dest = tmp_path / "opendm/model.py"
    altered = {**files, dest: {**files[dest], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="SHA-256"):
        fetch.restore_sources(repo, revision, altered)
    assert not list(tmp_path.iterdir())
    fetch.restore_sources(repo, revision, files)
    for path, item in files.items():
        fetch.verify(path, item)
    assert not (tmp_path / "unlisted.py").exists()
    dest.write_bytes(b"work in progress")
    with pytest.raises(FileExistsError):
        fetch.restore_sources(repo, revision, {dest: files[dest]})
    assert dest.read_bytes() == b"work in progress"


def test_campaign_evidence_is_complete():
    from assembly.experience import select

    campaign = ROOT / "results/campaign"
    records = campaign / "records"
    reports = sorted(records.glob("practice_*.json"))
    assert len(reports) == 6
    for path in reports:
        task = path.stem.removeprefix("practice_")
        training = json.loads((records / f"expert_{task}_train_0_8.json").read_bytes())[task]
        assert len(training["trials"]) == 8
        assert all(r["split"] == "train" for r in training["trials"])
        chosen = select(json.loads(path.read_bytes()))
        saved = json.loads((campaign / f"table_{task}.json").read_bytes())["selection"]
        assert all(chosen[k] == saved[k] for k in chosen)
    checks = [json.loads(line) for line in (records / "panel_checks.jsonl").read_bytes().splitlines()]
    assert len({item["file"] for item in checks}) == len(checks) == 9
    assert all(item["record"]["task"] == "panel_mount" for item in checks)
