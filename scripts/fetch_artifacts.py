"""Restore the assembly checkpoint and demonstrations listed in release/artifacts.json."""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("dataset", "model")
CHUNK = 4 * 1024 * 1024


def safe_name(value):
    """Accept portable relative paths, including when running on Windows."""
    if not isinstance(value, str) or not all(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
        and not part.endswith(".")
        and not re.fullmatch(
            r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])", part.split(".")[0]
        )
        for part in value.split("/")
    ):
        raise ValueError("unsafe path in release manifest")
    return value


def confined(root, name):
    path = root / name
    if path.resolve() != path or (path.exists() and not path.is_file()):
        raise ValueError(f"unsafe link or non-file: {name}")
    return path


def plan(root, mirror):
    manifest = json.loads((root / "release/artifacts.json").read_text(encoding="utf-8"))
    repo = safe_name(manifest["repo_id"])
    files = manifest["files"]
    if repo.count("/") != 1 or not isinstance(files, list) or not files:
        raise ValueError("invalid repository or empty release manifest")
    revisions = manifest["revisions"]
    for kind in KINDS:
        if "/" in safe_name(revisions[kind]):
            raise ValueError("invalid release revision")

    targets, sources, entries = set(), set(), []
    for row in files:
        kind = row["repo_type"]
        name, remote = safe_name(row["local"]), safe_name(row["remote"])
        if not (
            (kind == "model" and name == "results/fit/policy.npz")
            or (
                kind == "dataset"
                and name.startswith("runs/fit/")
                and name.endswith((".npz", ".parquet", ".json"))
            )
        ):
            raise ValueError(f"unexpected artifact location: {name}")
        if (
            type(row["bytes"]) is not int
            or row["bytes"] < 1
            or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        ):
            raise ValueError(f"invalid size or SHA-256: {name}")
        key = (kind, remote.casefold())
        if name.casefold() in targets or key in sources:
            raise ValueError(f"duplicate release entry: {name}")
        targets.add(name.casefold())
        sources.add(key)
        target = confined(root, name)
        source = confined(mirror, kind + "/" + remote) if mirror else None
        entries.append((row, target, source))
    return repo, revisions, entries


def matches(path, row):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == row["sha256"]


def download(repo, revision, row):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError("online mode needs huggingface_hub==2.7.0") from None
    try:
        # Use the Hub's normal authentication and cache. Never print Hub request details.
        return Path(
            hf_hub_download(
                repo_id=repo,
                repo_type=row["repo_type"],
                revision=revision,
                filename=row["remote"],
            )
        )
    except Exception as exc:  # noqa: BLE001 - redact SDK errors at this boundary
        raise RuntimeError(
            f"Hub download failed for {row['repo_type']}/{row['remote']} "
            f"({type(exc).__name__}). Check network and repository access."
        ) from None


def install(source, target, row):
    if not source.is_file() or source.stat().st_size != row["bytes"]:
        raise ValueError(f"missing source or wrong size: {row['remote']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / "artifact"
        digest = hashlib.sha256()
        with source.open("rb") as src, staged.open("wb") as dst:
            while block := src.read(CHUNK):
                digest.update(block)
                dst.write(block)
        if staged.stat().st_size != row["bytes"] or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"size or SHA-256 mismatch: {row['remote']}")
        staged.replace(target)


def run(root=ROOT, *, check=False, from_dir=None):
    mirror = Path(from_dir).resolve() if from_dir is not None else None
    repo, revisions, entries = plan(Path(root).resolve(), mirror)
    invalid = [entry for entry in entries if not matches(entry[1], entry[0])]
    if check and invalid:
        names = [row["local"] for row, _, _ in invalid[:5]]
        raise ValueError(
            f"{len(invalid)}/{len(entries)} files missing or corrupt: "
            + ", ".join(names)
            + (" ..." if len(invalid) > 5 else "")
        )

    def restore(entry):
        row, target, source = entry
        if source is None:
            source = download(repo, revisions[row["repo_type"]], row)
        install(source, target, row)

    if invalid:
        # Check access on one download before starting concurrent transfers.
        restore(invalid[0])
        with ThreadPoolExecutor(max_workers=6) as workers:
            for count, _ in enumerate(workers.map(restore, invalid[1:]), 2):
                if count % 25 == 0:
                    print(f"Restored {count}/{len(invalid)} files", flush=True)
    print(f"Verified {len(entries)} files, restored {len(invalid)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify locally without downloading or writing",
    )
    mode.add_argument(
        "--from-dir",
        type=Path,
        metavar="DIR",
        help="copy from DIR/model and DIR/dataset without network access",
    )
    args = parser.parse_args()
    try:
        run(check=args.check, from_dir=args.from_dir)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"fetch_artifacts: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
