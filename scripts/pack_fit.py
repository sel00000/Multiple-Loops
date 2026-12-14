"""Build and read back the standalone A0912 dual insertion submission."""

import argparse
import hashlib
import io
import json
import posixpath
import re
import shutil
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "submission/A0912-Assembly.zip"
CHUNK = 4 * 1024 * 1024
STORED = {".png", ".jpg", ".mp4", ".pdf", ".npz", ".parquet", ".webp"}
CLI = b'''"""Run the dual square insertion experiment."""

import sys

from .fit_eval import main

if __name__ == "__main__":
    args = sys.argv[1:]
    raise SystemExit(main(args[1:] if args[:1] == ["fit"] else args))
'''

# Shared modules imported when loading the fit simulator, viewer and renderer.
# Keep the source intact, without the other experiments' entry point or runs.
SHARED = [
    "__init__",
    "carrier",
    "control",
    "cube_bench",
    "cube_rebuild",
    "cube_video",
    "earth_dual",
    "earth_learning",
    "earth_sensing",
    "earth_task",
    "earth_video",
    "episodes",
    "scene",
    "sensors",
    "sky",
    "transfer_bench",
    "transfer_cases",
    "transfer_plan",
    "transfer_rig",
    "transfer_video",
    "vision_bench",
    "vision_buttons",
    "vision_camera",
    "vision_grip",
    "vision_motion",
    "vision_recovery",
    "vision_rig",
    "vision_studio",
    "vision_task",
]
STATIC = [
    "REPORT.md",
    "ARCHITECTURE.md",
    "scripts/fit_commands.py",
    "results/dex_independent/matches.csv",
    "results/dex_independent/trials.csv",
    "results/dm05/direct.json",
    "results/dm05/trials.csv",
    "results/live_precision/session.json",
    "results/live_precision/summary.json",
    "scripts/pack_fit.py",
    "scripts/requirements-fit.txt",
    "scripts/requirements-lerobot.txt",
    "Benchmark/leo/__init__.py",
    "Benchmark/leo/orbit.py",
    "Benchmark/rigs/__init__.py",
    "Benchmark/rigs/robot.py",
    "design/orbit/layouts.json",
    "models/doosan-robot2/LICENSE",
    "models/mujoco_menagerie/LICENSE",
    "models/mujoco_menagerie/robotiq_2f85/LICENSE",
    "models/oresat_1u/satellite.xml",
    "runs/fit/demo_rgb.npz",
]
REQUIRED = [
    "assembly/fit_camera.py",
    "assembly/fit_collect.py",
    "assembly/fit_env.py",
    "assembly/fit_eval.py",
    "assembly/fit_lerobot.py",
    "assembly/fit_policy.py",
    "assembly/fit_audit.py",
    "assembly/fit_media.py",
    "assembly/fit_registration.py",
    "assembly/fit_report.py",
    "assembly/fit_rollout.py",
    "tests/test_fit_env.py",
    "tests/test_fit_policy.py",
    "design/fit/report.html",
    "design/fit/print.cjs",
    "results/fit/assembly.mp4",
    "results/fit/comparison.json",
    "results/fit/comparison.mp4",
    "results/fit/policy.npz",
    "results/fit/report.pdf",
    "results/fit/report.html",
    "results/fit/trials.csv",
    "results/fit/start.png",
    "runs/fit/lerobot/meta/verification.json",
    "models/oresat_1u/source/LICENSE/cern_ohl_s_v2.pdf",
]


def _visible(folder):
    for f in folder.rglob("*"):
        if (
            f.is_file()
            and f.suffix.lower() not in {".tmp", ".part", ".pyc", ".zip", ".bak"}
            and not f.name.endswith("~")
            and not any(
                s.startswith(".")
                or s.lower() in {"__pycache__", "cache", "tmp", "node_modules"}
                for s in f.relative_to(folder).parts
            )
        ):
            yield f


def _paths(root):
    for path in STATIC:
        yield root / path
    for module in SHARED:
        yield root / "assembly" / f"{module}.py"
    for pattern in (
        "assembly/fit_*.py",
        "tests/test_fit*.py",
        "tests/test_pack_fit.py",
    ):
        yield from root.glob(pattern)
    meshes = set()
    for name in ("a0912_2f85_from_urdf.xml", "a0912_v.xml"):
        xml = root / "models" / name
        yield xml
        for mesh in ET.parse(xml).findall("asset/mesh[@file]"):
            meshes.add(xml.parent / mesh.attrib["file"])
    yield from meshes
    for folder in ("design/fit", "results/fit", "models/oresat_1u/source/LICENSE"):
        yield from _visible(root / folder)
    for part in ("data", "meta"):
        for f in _visible(root / "runs/fit/lerobot" / part):
            if f.suffix in {".json", ".parquet"}:
                yield f
    for folder in ("expert", "bc"):
        for f in (root / "runs/fit" / folder).glob("*.npz"):
            if not f.name.startswith("."):
                yield f


def _check_links(files):
    """Resolve local Markdown links against the layout after extraction."""
    targets = set(files) | {"SHA256SUMS"}
    for name in files:
        targets.update(p.as_posix() for p in PurePosixPath(name).parents)
    for name, path in files.items():
        if not name.lower().endswith(".md"):
            continue
        doc = path.read_text(encoding="utf-8")
        doc = re.sub(r"(?ms)^```.*?^```|`[^`\n]*`", "", doc)
        links = re.findall(r"\]\(\s*(<[^>\n]+>|[^\s)]+)", doc)
        links += re.findall(r"(?m)^\s*\[[^\]]+\]:\s*(<[^>\n]+>|\S+)", doc)
        links += re.findall(r"""(?:src|href)=["']([^"']+)["']""", doc)
        for link in links:
            url = urlsplit(link.strip("<>"))
            if url.scheme in {"http", "https", "mailto", "data"} or not url.path:
                continue
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(name), unquote(url.path))
            )
            if url.scheme or url.netloc or target not in targets:
                raise ValueError(f"broken link in {name}: {link}")


def _collect(root):
    # In an extracted submission the guide has already been renamed.
    guide = root / "SUBMISSION.md"
    if not guide.exists() and (root / "SHA256SUMS").is_file():
        guide = root / "README.md"
    files = {"assembly/__main__.py": CLI}
    seen = {"assembly/__main__.py", "sha256sums"}
    paths = [(f.relative_to(root).as_posix(), f) for f in _paths(root)]
    paths.extend(
        [
            ("README.md", guide),
            ("requirements.txt", root / "scripts/requirements-fit.txt"),
        ]
    )
    for name, path in paths:
        if (
            name.casefold() in seen
            or ".." in PurePosixPath(name).parts
            or any(c in name for c in "\\\n\r:")
            or path.resolve() != path
        ):
            raise ValueError(f"unsafe or duplicate archive entry: {name}")
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"missing or empty file: {path}")
        files[name] = path
        seen.add(name.casefold())
    for key in REQUIRED:
        if key not in files:
            raise FileNotFoundError(root / key)
    _check_links(files)
    return files


def _expected_hashes(root, files):
    """Bind the published traces, checkpoint and LeRobot export to their reports."""
    from assembly.fit_lerobot import _index

    def read(name):
        if name not in files:
            raise FileNotFoundError(root / name)
        return json.loads(files[name].read_text(encoding="utf-8"))

    dataset = root / "runs/fit/lerobot"
    index, _ = _index(dataset)
    results = "results/fit/"
    meta = "runs/fit/lerobot/meta/"
    verification = read(meta + "verification.json")
    summary = read(results + "summary.json")
    audit = read(results + "audit.json")
    registration = read(results + "registration.json")
    train = read(results + "train.json")
    if (
        verification != read(results + "lerobot.json")
        or verification["episodes"] != len(index)
        or verification["frames_verified"] != summary["train_frames"]
        or verification["frames_verified"]
        != sum(item["length"] for _, _, item in index)
        or not audit["verified"]
        or not all(
            r["checkpoint_sha256"] == summary["checkpoint_sha256"]
            for r in (train, registration, audit)
        )
    ):
        raise ValueError("inconsistent dataset or checkpoint reports")
    expected = {
        meta + "fit.json": verification["sha256"],
        meta + "stats.json": read(meta + "fit.json")["stats_sha256"],
        results + "policy.npz": summary["checkpoint_sha256"],
        results + "start.png": registration["reference_sha256"],
    }
    expert = read(results + "expert.json")
    captures = read(results + "capture.json")
    if not len(expert) == len(index) == summary["train"] == audit["train_episodes"]:
        raise ValueError("wrong demonstration count")
    for row, capture, (_, _, item) in zip(expert, captures, index, strict=True):
        if not (
            row["seed"] == capture["seed"] == item["seed"]
            and capture["sha256"] == item["source_sha256"]
        ):
            raise ValueError("unmatched demonstration")
    trials = read(results + "trials.json")
    bc = [row for row in trials if row["mode"] == "bc" and row.get("sha256")]
    if len(bc) != audit["bc_traces"] or len(trials) != audit["test_runs"]:
        raise ValueError("wrong evaluation count")
    for folder, prefix, rows in (("expert", "ik", expert), ("bc", "bc", bc)):
        base = f"runs/fit/{folder}/"
        traces = {f"{base}{prefix}_{r['seed']}.npz": r["sha256"] for r in rows}
        if len(traces) != len(rows) or set(traces) != {
            k for k in files if k.startswith(base)
        }:
            raise ValueError(f"missing, duplicate or unexpected {folder} trajectories")
        expected.update(traces)
    return expected


def _add(archive, name, source):
    # ZipInfo uses a fixed 1980 timestamp. Host permissions and mtimes are immaterial.
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = (
        ZIP_STORED if Path(name).suffix.lower() in STORED else ZIP_DEFLATED
    )
    sha = hashlib.sha256()
    stream = io.BytesIO(source) if isinstance(source, bytes) else source.open("rb")
    with stream, archive.open(info, "w") as target:
        while data := stream.read(CHUNK):
            sha.update(data)
            target.write(data)
    return sha.hexdigest()


def _manifest(hashes):
    return "".join(f"{sha}  {name}\n" for name, sha in sorted(hashes.items())).encode()


def _check_comparison(archive, hashes):
    report = json.loads(archive.read("results/fit/comparison.json"))
    for name, key in (
        ("comparison.mp4", "mp4_sha256"),
        ("policy.npz", "checkpoint_sha256"),
    ):
        if report[key] != hashes["results/fit/" + name]:
            raise ValueError(f"comparison.json does not match {name}")


def _verify(path, hashes):
    with ZipFile(path) as archive:
        if archive.namelist() != [*sorted(hashes), "SHA256SUMS"]:
            raise ValueError("missing, duplicate or out-of-order ZIP entries")
        if archive.read("SHA256SUMS") != _manifest(hashes):
            raise ValueError("incorrect SHA256SUMS manifest")
        _check_comparison(archive, hashes)
        # Reading to EOF also checks every member's ZIP CRC.
        for name, expected in hashes.items():
            digest = hashlib.sha256()
            with archive.open(name) as stream:
                while data := stream.read(CHUNK):
                    digest.update(data)
            if digest.hexdigest() != expected:
                raise ValueError(f"failed archive readback: {name}")


def pack(output=OUTPUT, *, root=ROOT):
    output = Path(output).absolute()
    if output.suffix.lower() != ".zip":
        raise ValueError("output must be a .zip file")
    root = root.resolve()
    files = _collect(root)
    expected = _expected_hashes(root, files)
    missing = expected.keys() - files.keys()
    if missing:
        raise FileNotFoundError(root / min(missing))
    output.parent.mkdir(exist_ok=True, parents=True)
    # Keep small ZIP writes off Windows-mounted drives. Verify the actual copy
    # on the destination volume before atomically replacing an older submission.
    with TemporaryDirectory() as local, TemporaryDirectory(dir=output.parent) as dest:
        scratch, staged = Path(local) / output.name, Path(dest) / output.name
        hashes = {}
        with ZipFile(scratch, "w") as archive:
            for name, source in sorted(files.items()):
                hashes[name] = _add(archive, name, source)
                if name in expected and hashes[name] != expected[name]:
                    raise ValueError(f"source checksum mismatch: {name}")
            _add(archive, "SHA256SUMS", _manifest(hashes))
        with scratch.open("rb") as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)
        _verify(staged, hashes)
        staged.replace(output)
    print(f"{output}  {len(hashes) + 1} files  {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    pack(parser.parse_args().output)
