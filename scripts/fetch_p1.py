"""Restore selected p1 files from pinned Hub commits. Never replace different files."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REPO = "sel0000/p1"
GROUPS = {
    "runtime": ("model", ("runs/autonomy/",)),
    "training": ("model", ("runs/autonomy/", "results/earth_dual/")),
    "legacy": ("model", ("runs/table/", "results/campaign/", "results/fit/")),
    "demos": ("dataset", ("runs/table/lerobot/", "runs/fit/lerobot/")),
    "task": ("dataset", ("task/",)),
    "extra": ("dataset", ("runs/fit/", "runs/table/train/", "runs/table/live/")),
}


def plan(root, manifest, requested):
    groups = set(GROUPS) if "all" in requested else {"runtime", *requested}
    if manifest["repo_id"] != REPO or not groups <= GROUPS.keys():
        raise ValueError("Unexpected repository or group")
    seen = set()
    jobs = []
    for item in manifest["files"]:
        name, group, kind = item["path"], item["group"], item["type"]
        expected_kind, prefixes = GROUPS[group]
        revision = manifest["revisions"][kind]
        if (
            kind != expected_kind
            or not name.startswith(prefixes)
            or not re.fullmatch(r"[A-Za-z0-9_][\w.-]*(?:/[A-Za-z0-9_][\w.-]*)*", name)
            or not re.fullmatch("[a-f0-9]{40}", revision)
            or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
            or item["bytes"] <= 0
            or name in seen
            or (group == "task" and (not name.endswith(".mp4") or name.count("/") != 1))
        ):
            raise ValueError(f"Invalid manifest entry {name}")
        seen.add(name)
        if group not in groups:
            continue
        target = (root.parent if group == "task" else root) / name
        if target.resolve() != target or target.is_symlink():
            raise ValueError(f"Refusing linked path {target}")
        jobs.append((item, target, revision))
    if {row[0]["group"] for row in jobs} != groups:
        raise ValueError("Selected group missing from manifest")
    return jobs


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        raise ValueError(f"Missing file or size mismatch at {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch at {path}")


def restore(job):
    from huggingface_hub import hf_hub_download

    item, target, revision = job
    try:
        cached = hf_hub_download(
            REPO, item["path"], repo_type=item["type"], revision=revision, token=True
        )
    except Exception:
        raise OSError(
            f"Could not fetch {item['path']} from {REPO}. Check Hub access, login and network."
        ) from None
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != target:
        raise ValueError(f"Refusing linked path {target}")
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "copy"
        shutil.copyfile(cached, staged)
        verify(staged, item)
        # Publish only a complete file, without clobbering a concurrent writer.
        os.link(staged, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help=", ".join([*GROUPS, "all"]) + " (always includes runtime)")
    parser.add_argument("--check", action="store_true", help="Verify local files offline")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if set(args.groups) - GROUPS.keys() - {"all"}:
        parser.error("Unknown group")
    manifest = json.loads((ROOT / "release/p1.json").read_bytes())
    jobs = plan(ROOT, manifest, args.groups)
    pending = []
    for job in jobs:
        item, target, _ = job
        if target.exists() or args.check:
            verify(target, item)
        else:
            pending.append(job)
    if pending:
        print(f"Fetching {len(pending)} files from {REPO}", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, _ in enumerate(pool.map(restore, pending), 1):
                if i % 25 == 0:
                    print(f"{i}/{len(pending)}", flush=True)
    print(f"SHA-256 verified for {len(jobs)} files ({sum(j[0]['bytes'] for j in jobs):,} bytes)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
