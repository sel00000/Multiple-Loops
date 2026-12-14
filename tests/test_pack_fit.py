"""Exercise the submission writer without requiring the full experiment."""

import hashlib
import json
import os
from zipfile import ZipFile

import pytest

from scripts import pack_fit as builder


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name, text in {
        "SUBMISSION.md": "[Report](REPORT.md#results) · [Hashes](SHA256SUMS)",
        "REPORT.md": "[Guide](README.md) · [Samples](results/fit/) · [Plot](<results/fit/demo 1.png>)",
        "scripts/requirements-fit.txt": "numpy\n",
        "results/fit/demo 1.png": "pixels",
        "results/fit/comparison.mp4": "video",
        "results/fit/policy.npz": "weights",
        "results/fit/comparison.json": json.dumps(
            {
                "mp4_sha256": hashlib.sha256(b"video").hexdigest(),
                "checkpoint_sha256": hashlib.sha256(b"weights").hexdigest(),
            }
        ),
    }.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")

    def paths(root):
        yield root / "REPORT.md"
        yield root / "scripts/requirements-fit.txt"
        yield from builder._visible(root / "results/fit")

    monkeypatch.setattr(builder, "_paths", paths)
    monkeypatch.setattr(builder, "REQUIRED", ["results/fit/demo 1.png"])
    monkeypatch.setattr(builder, "_expected_hashes", lambda root, files: {})
    return tmp_path


def test_identical_repack_and_standalone_checksums(project):
    for name in ("demo.zip", "cache/draft.png", ".hidden", "film.mp4.tmp"):
        path = project / "results/fit" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"omit")
    first, second = project / "a.zip", project / "b.zip"
    builder.pack(first, root=project)
    with ZipFile(first) as z:
        assert z.read("README.md") == (project / "SUBMISSION.md").read_bytes()
        assert z.read("requirements.txt") == z.read("scripts/requirements-fit.txt")
        assert [p for p in z.namelist() if p.startswith("results/")] == [
            "results/fit/comparison.json",
            "results/fit/comparison.mp4",
            "results/fit/demo 1.png",
            "results/fit/policy.npz",
        ]
        manifest = z.read("SHA256SUMS").decode().splitlines()
        assert manifest == [
            f"{hashlib.sha256(z.read(name)).hexdigest()}  {name}"
            for name in sorted(set(z.namelist()) - {"SHA256SUMS"})
        ]
        z.extractall(project / "unpacked")
    os.utime(project / "unpacked/README.md", (1234567890, 1234567890))
    builder.pack(second, root=project / "unpacked")
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize("target", ["../leak", "results/fit/demo%202.png", "/tmp/x"])
def test_invalid_relative_link(project, target):
    (project / "REPORT.md").write_text(f"![figure]({target})")
    with pytest.raises(ValueError, match="broken link in REPORT.md"):
        builder._collect(project)


def test_duplicate_or_missing_source(project, monkeypatch):
    duplicate = project / "report.MD"
    original = builder._paths
    monkeypatch.setattr(builder, "_paths", lambda root: [*original(root), duplicate])
    with pytest.raises(ValueError, match="duplicate archive entry"):
        builder._collect(project)
    monkeypatch.setattr(builder, "_paths", original)
    (project / "results/fit/demo 1.png").unlink()
    with pytest.raises(FileNotFoundError):
        builder._collect(project)


def test_failed_verification_preserves_existing_archive(project, monkeypatch):
    output = project / "submission.zip"
    output.write_bytes(b"previous")
    monkeypatch.setattr(builder, "_expected_hashes", lambda *_: {"REPORT.md": "bad"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        builder.pack(output, root=project)
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("name", ["comparison.mp4", "policy.npz"])
def test_comparison_bound_to_archived_video_and_policy(project, name):
    (project / "results/fit" / name).write_bytes(b"replaced")
    output = project / "submission.zip"
    with pytest.raises(ValueError, match=f"comparison.json does not match {name}"):
        builder.pack(output, root=project)
    assert not output.exists()
