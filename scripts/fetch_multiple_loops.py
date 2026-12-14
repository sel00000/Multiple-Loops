"""Restore pinned Multiple Loops artifacts and, for legacy/all, the two upstream source trees."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "sel0000/Multiple-Loops"
VLA = {
    "jhz1192/PocketDP3": ("Diffusion_Policy-PocketDP3-main", 39),
    "dexmal/opendm": ("VLA-opendm-main", 46),
}
MAX_ARCHIVE = 32 * 1024 * 1024
SAFE_PATH = re.compile(r"[A-Za-z0-9_][\w.-]*(?:/[A-Za-z0-9_][\w.-]*)*")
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
            or not SAFE_PATH.fullmatch(name)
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


def source_plan(root, lock):
    """Allow only paths from the two campaign archives, including empty __init__.py."""
    if lock.keys() != VLA.keys():
        raise ValueError("Unexpected upstream repositories")
    jobs = {}
    for repo, (folder, count) in VLA.items():
        entry = lock[repo]
        revision = entry["revision"]
        if not re.fullmatch("[a-f0-9]{40}", revision) or len(entry["files"]) != count:
            raise ValueError(f"Invalid source revision or file count for {repo}")
        files = {}
        for item in entry["files"]:
            name = item["path"]
            target = root.parent / "VLA" / folder / name
            if (
                not SAFE_PATH.fullmatch(name)
                or target in files
                or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
                or not 0 <= item["bytes"] <= MAX_ARCHIVE
                or target.resolve() != target
                or target.is_symlink()
            ):
                raise ValueError(f"Invalid VLA source path or metadata for {name}")
            files[target] = item
        jobs[repo, revision] = files
    return jobs


def restore_sources(repo, revision, missing):
    """Check all selected bytes before installing any source from this archive."""
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    with urlopen(url, timeout=90) as response:
        data = response.read(MAX_ARCHIVE + 1)
    if len(data) > MAX_ARCHIVE:
        raise ValueError(f"Oversized source archive for {repo}")
    prefix = f"{repo.split('/')[1]}-{revision}/"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        staged = {}
        for target, item in missing.items():
            member = prefix + item["path"]
            if member not in archive.namelist() or archive.getinfo(member).file_size != item["bytes"]:
                raise ValueError(f"Missing source or size mismatch at {member}")
            payload = archive.read(member)
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch at {member}")
            staged[target] = payload
    for target, payload in staged.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != target:
            raise ValueError(f"Refusing linked path {target}")
        with TemporaryDirectory(dir=target.parent) as tmp:
            copy = Path(tmp) / "source"
            copy.write_bytes(payload)
            os.link(copy, target)


def restore(job):
    from huggingface_hub import hf_hub_download

    item, target, revision = job
    try:
        cached = hf_hub_download(
            REPO, item["path"], repo_type=item["type"], revision=revision
        )
    except Exception:
        raise OSError(
            f"Could not fetch {item['path']} from {REPO}. Check the network and repository access."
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
    manifest = json.loads((ROOT / "release/multiple-loops.json").read_bytes())
    jobs = plan(ROOT, manifest, args.groups)
    sources = {}
    if {"legacy", "all"}.intersection(args.groups):
        sources = source_plan(ROOT, json.loads((ROOT / "release/vla.json").read_bytes()))
    downloads = {}
    for key, files in sources.items():
        downloads[key] = {}
        for target, item in files.items():
            if target.exists() or args.check:
                verify(target, item)
            else:
                downloads[key][target] = item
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
    for (repo, revision), missing in downloads.items():
        if missing:
            print(f"Fetching {len(missing)} sources from {repo}@{revision}", flush=True)
            restore_sources(repo, revision, missing)
        print(f"SHA-256 verified for {len(sources[repo, revision])} files from {repo}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
