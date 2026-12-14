"""Stage only runtime sources, assets, one NPZ and sidecar. Compare from outside."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "__init__",
    "autonomous",
    "carrier",
    "cell_vision",
    "control",
    "cube_rebuild",
    "earth_dual",
    "earth_learning",
    "earth_sensing",
    "earth_task",
    "episodes",
    "fit_camera",
    "fit_env",
    "fit_policy",
    "fit_rollout",
    "mission",
    "scene",
    "sky",
    "sensors",
    "transfer_bench",
    "transfer_cases",
    "transfer_plan",
    "transfer_rig",
    "unified_model",
    "vision_buttons",
    "vision_camera",
    "vision_grip",
    "vision_motion",
    "vision_recovery",
    "vision_rig",
    "vision_task",
    "workcell",
]
FILES = [
    "design/orbit/layouts.json",
    "runs/autonomy/unified.npz",
    "runs/autonomy/unified.json",
    "scripts/offline_autonomy.sh",
    "scripts/airgap/sitecustomize.py",
    "scripts/portable_trial.py",
    "scripts/goal_assembly.py",
    "Benchmark/rigs/__init__.py",
    "Benchmark/rigs/robot.py",
    "Benchmark/leo/__init__.py",
    "Benchmark/leo/orbit.py",
    *(f"assembly/{module}.py" for module in MODULES),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(root):
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / rel, dst)
    shutil.copytree(
        ROOT / "models", root / "models", ignore=shutil.ignore_patterns(".git", "__pycache__")
    )
    return {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "results/autonomy/standalone.json")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if not a.python.is_file():
        raise FileNotFoundError(a.python)
    previous = ROOT / "results/autonomy/suite/episodes.jsonl"
    reference = [
        x["result"]
        for x in map(json.loads, previous.read_bytes().splitlines())
        if x["case"]["group"] in ("challenge", "refuse")
    ]
    if len(reference) != 49:
        raise ValueError("incomplete measurements")
    with tempfile.TemporaryDirectory(prefix="a0912-proof-") as tmp:
        root = Path(tmp)
        manifest = stage(root)
        jobs = [{"prompt": r["requested"], "index": r["index"]} for r in reference]
        (root / "queries.json").write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        env = {
            "ASSEMBLY_PYTHON": str(a.python.absolute()),
            "PATH": "/usr/bin:/bin",
            "HOME": tmp,
            "LANG": "C.UTF-8",
        }
        subprocess.run(
            [
                "bash",
                "scripts/offline_autonomy.sh",
                "-m",
                "scripts.portable_trial",
                "--jobs",
                str(a.jobs),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        actual = list(map(json.loads, (root / "answers.jsonl").read_bytes().splitlines()))
        if actual != reference:
            mismatches = [
                i for i, (r, t) in enumerate(zip(actual, reference, strict=True)) if r != t
            ]
            raise ValueError(f"mismatched full records: {mismatches}")
        versions = subprocess.check_output(
            [
                str(a.python.absolute()),
                "-I",
                "-c",
                "import importlib.metadata as m,json; print(json.dumps({d.name:d.version for d in m.distributions()}))",
            ],
            cwd=root,
            env=env,
            text=True,
        )
        report = {
            "same": len(actual),
            "input_fields": ["prompt", "index"],
            "runtime": json.loads(versions),
            "files": manifest,
            "queries": digest(root / "queries.json"),
            "answers": digest(root / "answers.jsonl"),
            "compared_to": digest(previous),
            "evaluator": digest(Path(__file__)),
        }
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Matching complete records", report["same"])


if __name__ == "__main__":
    main()
