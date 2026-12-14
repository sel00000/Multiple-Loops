"""Compare two complete LeRobot exports independent of JSON ordering and file metadata."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .fit_lerobot import MANIFEST, read_episodes

REFERENCE = Path(__file__).resolve().parents[1] / "runs/fit/lerobot"
FIELDS = ("timestamp", "state", "action", "rgb")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def files(directory):
    """Keep byte differences visible even when every observation matches."""
    hashes = {}
    for part in ("meta", "data"):
        for path in sorted((directory / part).rglob("*")):
            if path.is_file() and path.suffix in {".parquet", ".json"}:
                with path.open("rb") as f:
                    hashes[path.relative_to(directory).as_posix()] = (
                        hashlib.file_digest(f, "sha256").hexdigest()
                    )
    if hashes[MANIFEST] != read(directory / "meta/verification.json")["sha256"]:
        raise ValueError("unverified LeRobot manifest")
    return hashes


def verify_rows(first, second):
    """Both readers also validate every index, task label and sample signature."""
    count, frames = 0, 0
    for a, b in zip(first, second, strict=True):
        if {k: v for k, v in a.items() if k not in FIELDS} != {
            k: v for k, v in b.items() if k not in FIELDS
        }:
            raise ValueError(f"episode {count} provenance differs")
        for name in FIELDS:
            if a[name].dtype != b[name].dtype or not np.array_equal(a[name], b[name]):
                raise ValueError(f"episode {count} differs in {name}")
        count += 1
        frames += len(a["timestamp"])
    if not count:
        raise ValueError("empty dataset")
    return count, frames


def compare(reference, rebuilt):
    if reference.resolve() == rebuilt.resolve():
        raise ValueError("choose a separate regenerated dataset")
    first, second = files(reference), files(rebuilt)
    for name in ("meta/info.json", "meta/stats.json"):
        if read(reference / name) != read(rebuilt / name):
            raise ValueError(f"different values in {name}")
    count, frames = verify_rows(read_episodes(reference), read_episodes(rebuilt))
    return {
        "episodes": count,
        "frames": frames,
        "equal_fields": list(FIELDS),
        "matching_episode_provenance": True,
        "matching_statistics": True,
        "reference_manifest_sha256": first[MANIFEST],
        "regenerated_manifest_sha256": second[MANIFEST],
        "different_file_bytes": [
            name
            for name in sorted(first.keys() | second.keys())
            if first.get(name) != second.get(name)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.reference, args.rebuilt), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"dataset comparison failed: {exc}\n")
