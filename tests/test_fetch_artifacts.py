"""Offline release restoration with tiny fake files. No Hub requests."""

import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import fetch_artifacts as fetch


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "project"
    mirror = tmp_path / "HuggingFace"
    (root / "scripts").mkdir(parents=True)
    (root / "release").mkdir()
    shutil.copyfile(fetch.__file__, root / "scripts/fetch_artifacts.py")
    manifest = {
        "repo_id": "example/assembly",
        "revisions": {"dataset": "main", "model": "f" * 40},
        "files": [],
    }
    for kind, remote, local in [
        ("dataset", "meta/info.json", "runs/fit/lerobot/meta/info.json"),
        ("model", "policy.npz", "results/fit/policy.npz"),
    ]:
        path = mirror / kind / remote
        path.parent.mkdir(parents=True)
        data = kind.encode()
        path.write_bytes(data)
        manifest["files"].append(
            {
                "repo_type": kind,
                "remote": remote,
                "local": local,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    (root / "release/artifacts.json").write_text(json.dumps(manifest))
    return root, mirror, manifest


def invoke(root, *args):
    return subprocess.run(
        [sys.executable, "-I", "-S", root / "scripts/fetch_artifacts.py", *args],
        cwd=root.parent,
        text=True,
        capture_output=True,
        check=False,
    )


def test_cli_offline_check_restore_and_skip(release):
    root, mirror, manifest = release
    before = invoke(root, "--check")
    assert before.returncode == 1 and "2/2" in before.stderr
    assert not (root / "runs").exists()
    assert invoke(root, "--from-dir", mirror).returncode == 0
    assert invoke(root, "--check").returncode == 0
    assert "restored 0" in invoke(root).stdout  # -S prevents importing the optional SDK
    assert invoke(root, "--from-dir", mirror, "--check").returncode == 2
    policy = root / manifest["files"][1]["local"]
    policy.write_bytes(b"other")  # correct size, wrong SHA
    assert invoke(root, "--check").returncode == 1
    assert "restored 1" in invoke(root, "--from-dir", mirror).stdout
    assert policy.read_bytes() == b"model"


@pytest.mark.parametrize("bad", [b"x", b"WRONG"])
def test_bad_source_keeps_old_target_and_cleans_up(release, bad):
    root, mirror, manifest = release
    fetch.run(root, from_dir=mirror)
    policy = root / manifest["files"][1]["local"]
    policy.write_bytes(b"old")
    (mirror / "model/policy.npz").write_bytes(bad)
    with pytest.raises(ValueError, match="size|SHA-256"):
        fetch.run(root, from_dir=mirror)
    assert policy.read_bytes() == b"old" and list(policy.parent.iterdir()) == [policy]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("remote", "../secret"),
        ("remote", r"C:\secret"),
        ("remote", "/home/user"),
        ("local", "runs/fit/../../over.npz"),
        ("local", "scripts/other.py"),
        ("repo_type", "space"),
        ("bytes", -1),
        ("sha256", "bad"),
    ],
)
def test_manifest_rejected_before_copying(release, field, value):
    root, mirror, manifest = release
    manifest["files"][1][field] = value
    (root / "release/artifacts.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        fetch.run(root, from_dir=mirror)
    assert not (root / "runs").exists()


def test_duplicate_and_symlink_rejected(release):
    root, mirror, manifest = release
    path = root / "release/artifacts.json"
    path.write_text(json.dumps(manifest | {"files": manifest["files"] * 2}))
    with pytest.raises(ValueError, match="duplicate"):
        fetch.run(root, from_dir=mirror)
    path.write_text(json.dumps(manifest))
    try:
        (root / "runs").symlink_to(mirror, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ValueError, match="unsafe link"):
        fetch.run(root, from_dir=mirror)
    assert not (mirror / "fit").exists()


def test_hub_revision_routing_and_sanitized_errors(release, monkeypatch):
    root, mirror, manifest = release
    requests = []

    def fake_hub(**kwargs):
        requests.append(kwargs)
        return mirror / kwargs["repo_type"] / kwargs["filename"]

    sdk = SimpleNamespace(hf_hub_download=fake_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub", sdk)
    fetch.run(root)
    fetch.run(root)
    assert requests == [
        {
            "repo_id": manifest["repo_id"],
            "repo_type": row["repo_type"],
            "filename": row["remote"],
            "revision": manifest["revisions"][row["repo_type"]],
        }
        for row in manifest["files"]
    ]

    def error(**_):
        raise RuntimeError("sensitive-request-details")

    sdk.hf_hub_download = error
    (root / "results/fit/policy.npz").unlink()
    with pytest.raises(RuntimeError, match="Hub download failed") as exc:
        fetch.run(root)
    assert "sensitive-request-details" not in str(exc.value)
