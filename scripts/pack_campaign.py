"""Build and CRC check the two local demonstration packages. No upload."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
TABLE = ROOT / "runs/table"
FIT = ROOT / "runs/fit"
NAME = "Assembly-AI-VLA-main"
IGNORE = {"__pycache__", ".pytest_cache", ".git", ".cache", ".ruff_cache", "node_modules"}


def campaign_sources():
    """Only package verified upstream files, even when a full local checkout exists."""
    if __package__:
        from .fetch_multiple_loops import source_plan, verify
    else:
        from fetch_multiple_loops import source_plan, verify

    lock = json.loads((ROOT / "release/vla.json").read_bytes())
    for group in source_plan(ROOT, lock).values():
        for path, item in group.items():
            verify(path, item)
            yield path


def files(paths):
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        for item in sorted(path.rglob("*")) if path.is_dir() else (path,):
            if not item.is_file() or item.is_symlink() or IGNORE.intersection(item.parts):
                continue
            if item.name.startswith(".env") or item.suffix in (".pyc", ".pyo"):
                continue
            if not item.resolve().is_relative_to(BASE.resolve()):
                raise ValueError(item)
            yield item


def package(out, group, paths):
    name = out / f"A0912-{group}.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as stream:
        for item in files(paths):
            rel = (
                Path(NAME) / item.relative_to(ROOT)
                if item.is_relative_to(ROOT)
                else item.relative_to(BASE)
            )
            stream.write(item, rel.as_posix())
    with zipfile.ZipFile(name) as stream:
        names = stream.namelist()
        if len(set(names)) != len(names) or stream.testzip() is not None:
            raise RuntimeError(f"corrupt archive {name}")
    with name.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    name.with_suffix(".zip.sha256").write_text(f"{sha}  {name.name}\n", encoding="ascii")
    print(name, len(names), name.stat().st_size, sha, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["demo", "data", "both"], default="both", nargs="?")
    p.add_argument("--output", type=Path, default=ROOT / "exports")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.group in ("demo", "both"):
        paths = [
            *ROOT.glob("*.md"),
            ROOT / "A0912-demo.cmd",
            ROOT / "requirements.txt",
            *(
                ROOT / d
                for d in (
                    "Benchmark",
                    "design",
                    "docs",
                    "models",
                    "assembly",
                    "scripts",
                    "examples",
                    "architecture",
                    "release",
                    "tests",
                    "results",
                )
            ),
            TABLE / "checkpoints",
            TABLE / "skills",
            TABLE / "live/peg_in_hole-1797278428215536226/live.pt",
            TABLE / "live/peg_in_hole-1797278428215536226/queries.csv",
            TABLE / "live/peg_in_hole-1797278428215536226/session.json",
            *campaign_sources(),
        ]
        package(a.output, "demo", paths)
    if a.group in ("data", "both"):
        clips = sorted((BASE / "task").glob("*.mp4"))
        if len(clips) != 26:
            raise ValueError("the original 26 task files are required")
        package(
            a.output,
            "data",
            [
                TABLE / "lerobot",
                FIT / "lerobot",
                FIT / "expert",
                FIT / "bc",
                FIT / "demo_rgb.npz",
                *(TABLE / "live/peg_in_hole-1797278428215536226").glob("episode_*"),
                *clips,
            ],
        )


if __name__ == "__main__":
    main()
