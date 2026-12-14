"""Create a local, self-contained A0912 presentation and evaluation package."""

import argparse
from pathlib import Path

from scripts.pack_campaign import BASE, ROOT, package

TESTS = (
    "adapt",
    "autodex",
    "autonomous",
    "dispatch41",
    "goal_assembly",
    "mission",
    "offline_autonomy",
    "socket_recovery",
    "unified",
    "workcell",
)
MODULES = (
    "autonomous_demo.sh",
    "offline_autonomy.sh",
    "airgap",
    "assemble.py",
    "friction.py",
    "goal_assembly.py",
    "autonomy_movie.py",
    "autonomy_report.py",
    "constraint_audit.py",
    "independent.py",
    "novel_assembly.py",
    "reference_check.py",
    "portable_trial.py",
    "standalone_proof.py",
    "requirements-autonomy.txt",
    "requirements-dm05.txt",
    "pack_campaign.py",
    "pack_autonomy.py",
)


def build(out):
    clips = sorted((BASE / "task").glob("*.mp4"))
    if len(clips) != 26:
        raise ValueError("incomplete video references")
    out.mkdir(exist_ok=True, parents=True)
    files = [
        ROOT / p
        for p in (
            "AUTONOMY.md",
            "A0912-autonomous.cmd",
            "CAMPAIGN.md",
            "Benchmark",
            "assembly",
            "models",
            "design/orbit",
            "examples/autonomy",
            "architecture/autonomy-spec.md",
            "docs/superpowers/plans/2026-12-15-autonomy.md",
            "runs/autonomy",
            "results/autonomy",
            "results/earth_dual/dual.npz",
        )
    ]
    files.extend(ROOT / "scripts" / name for name in MODULES)
    files.extend(ROOT / "tests" / f"test_{name}.py" for name in TESTS)
    package(out, "autonomy", [*files, *clips])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "exports")
    build(p.parse_args().output)
