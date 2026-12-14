"""Rebuild the original offline ZIP from the Git checkout and verified Hub files."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import pack_fit


def restore(target):
    """Map the repository layout and hosted documentation back to offline paths."""
    release = ROOT / "release"
    aliases = {
        "README.md": "SUBMISSION.md",
        "requirements.txt": "scripts/requirements-fit.txt",
    }
    links = json.loads((release / "local_links.json").read_text(encoding="utf-8"))
    checks = release / "SHA256SUMS"
    shutil.copyfile(checks, target / checks.name)
    for line in checks.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        local = aliases.get(name, name)
        # The campaign runs on 4.1. Rebuild the signed 4.0.1 snapshot from
        # its archived sources, subject to the same per-file hash check.
        original = release / "original" / (local + ".orig")
        src, dst = (original if original.exists() else ROOT / local), target / name
        if not src.resolve().is_relative_to(ROOT) or not dst.resolve().is_relative_to(
            target
        ):
            raise ValueError("invalid release path")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if local in links:
            text = src.read_text(encoding="utf-8")
            if local == "SUBMISSION.md":
                text = text[text.index("# A0912 ") :]
            for url, relative in links[local].items():
                text = text.replace(f"]({url})", f"]({relative})")
            dst.write_bytes(text.encode("utf-8"))
        else:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        with dst.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"file differs from the verified release: {local}")


def main():
    report = json.loads(
        (ROOT / "release/verification.json").read_text(encoding="utf-8")
    )
    output = ROOT / "submission/A0912-Assembly.zip"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=output.parent) as dest:
        source = Path(tmp).resolve()
        restore(source)
        staged = Path(dest) / output.name
        pack_fit.pack(staged, root=source)
        with staged.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != report["archive_sha256"]
            ):
                raise ValueError(
                    "ZIP differs from reference. Check Python and compression versions."
                )
        staged.replace(output)
    print(f"Verified {output.name}  {report['archive_sha256']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Cannot rebuild submission: {exc}")
