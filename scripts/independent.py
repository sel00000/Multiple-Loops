"""Launch the final dispatcher on a minimal runtime tree, then score its outputs externally."""

import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from scripts.standalone_proof import ROOT, digest, stage


def execute(job):
    import mujoco

    from scripts.assemble import execute as assemble
    from scripts.portable_trial import check

    check()
    if set(job) != {"prompt", "index"}:
        raise RuntimeError("unexpected input")
    count = 0

    def observe(rig):
        nonlocal count
        count += 1
        ids = rig.model.eq_type == mujoco.mjtEq.mjEQ_WELD
        if rig.data.eq_active[ids].any():
            raise RuntimeError("active weld")

    r = assemble(**job, hook=observe)
    r["monitored_ticks"] = count
    check()
    return r


def worker(jobs):
    queries = json.loads((ROOT / "queries.json").read_bytes())
    with (
        (ROOT / "answers.jsonl").open("x", encoding="utf-8") as f,
        ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool,
    ):
        for i, result in enumerate(pool.map(execute, queries), 1):
            print(
                json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True),
                file=f,
                flush=True,
            )
            if i % 10 == 0:
                print(i, len(queries), flush=True)


def evaluate(python, jobs, out):
    from assembly.autonomous import new_log
    from assembly.autonomy_eval import CHALLENGE, EXPLORATION, PROMPT_SHA
    from assembly.unified_model import DEFAULT
    from scripts.goal_assembly import GOAL

    if digest(CHALLENGE) != PROMPT_SHA or out.exists() or not python.is_file():
        raise ValueError(
            "expected frozen questions, fresh output and a minimal Python installation"
        )
    cases = json.loads(CHALLENGE.read_bytes())
    cases.append(
        {
            "prompt": "작업대의 부품 세 개를 모두 조립해 줘",
            "expected": ["satellite_join", "panel_mount", "part_fit"],
        }
    )
    if not GOAL.fullmatch("".join(cases[-1]["prompt"].split())):
        raise ValueError("invalid objective")
    with tempfile.TemporaryDirectory(prefix="a0912-free-") as tmp:
        root = Path(tmp)
        files = stage(root)
        for name in ("assemble", "friction", "independent", "standalone_proof"):
            rel = f"scripts/{name}.py"
            shutil.copy2(ROOT / rel, root / rel)
            files[rel] = digest(root / rel)
        questions = [{"prompt": r["prompt"], "index": 93020 + i} for i, r in enumerate(cases)]
        (root / "queries.json").write_text(
            json.dumps(questions, ensure_ascii=False), encoding="utf-8"
        )
        env = {
            "ASSEMBLY_PYTHON": str(python.absolute()),
            "PATH": "/usr/bin:/bin",
            "HOME": tmp,
            "LANG": "C.UTF-8",
        }
        subprocess.run(
            [
                "bash",
                "scripts/offline_autonomy.sh",
                "-m",
                "scripts.independent",
                "--worker",
                "--jobs",
                str(jobs),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        answers = list(map(json.loads, (root / "answers.jsonl").read_bytes().splitlines()))
        env_versions = subprocess.check_output(
            [
                str(python.absolute()),
                "-I",
                "-c",
                "import importlib.metadata as m,json; print(json.dumps({d.name:d.version for d in m.distributions()}))",
            ],
            cwd=root,
            env=env,
            text=True,
        )
        summary = {
            "completed": 0,
            "tasks": 0,
            "refused": 0,
            "negative": 0,
            "explored": 0,
            "unscored": 0,
        }
        for r, true, q in zip(answers, cases, questions, strict=True):
            if (
                r["requested"] != q["prompt"]
                or r["index"] != q["index"]
                or r["model_sha256"] != digest(DEFAULT)
            ):
                raise ValueError("changed input or weights")
            keys = true["expected"]
            if not keys:
                summary["negative"] += 1
                summary["refused"] += int(
                    not r["monitored_ticks"]
                    and not r["steps"]
                    and r["success"] is False
                    and not r["plan"]
                )
            elif keys[0] in EXPLORATION:
                summary["unscored"] += 1
                summary["explored"] += int(
                    r["plan"] == keys
                    and r["reason"] == EXPLORATION[keys[0]]
                    and r["success"] is None
                    and r["monitored_ticks"] > 0
                )
            else:
                summary["tasks"] += 1
                if r["success"] is True:
                    if (
                        keys != r["plan"]
                        or not r["monitored_ticks"]
                        or set(r["scores"]) != set(keys)
                    ):
                        raise ValueError("invalid action plan")
                    for k in keys:
                        s = r["scores"][k]
                        if s["success"] is not True or s.get("matched") != s.get("needed"):
                            raise ValueError("incomplete task")
                    summary["completed"] += 1
        new_log(
            out,
            {
                "summary": summary,
                "results": answers,
                "inputs": digest(root / "queries.json"),
                "sha256": digest(DEFAULT),
                "runtime": json.loads(env_versions),
                "files": files,
                "challenge": PROMPT_SHA,
            },
        )
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "results/autonomy/independent.json")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a.jobs)
    else:
        if a.python is None:
            p.error("--python required")
        evaluate(a.python, a.jobs, a.out)
