"""Frozen local evaluation. Labels and camera fixtures belong to this process, never to model inputs."""

import argparse
import json
import os
import socket
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco

from .adapt import BASE
from .autonomous import evaluate_table, new_log, run
from .mission import held_out
from .scene import ROOT, TASKS
from .transfer_cases import CASES
from .unified_model import DEFAULT, Model, fingerprint

CHALLENGE = ROOT / "Benchmark/challenge.json"
PROMPT_SHA = "e831120943b2cff0489b1b12c8faed8558fb53c427cef8e17e1893131c6d8704"
TABLE = (*TASKS, "sensor_insert")
TRAYS = [
    ("satellite_join", "part_fit", "panel_mount"),
    ("pick_place", "module_dock", "peg_in_hole"),
    ("panel_mount", "peg_in_hole", "sensor_insert"),
]
EXPLORATION = {"case:41": "exploration", "case:W0": "paths"}
COMPOUND = [
    (
        "위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘",
        ["satellite_join", "panel_mount", "part_fit"],
    ),
    ("커넥터를 꽂기 전에 패널을 장착해 줘", ["panel_mount", "part_fit"]),
    (
        "센서를 설치하고 핀을 삽입한 뒤 패널을 달아 줘",
        ["sensor_insert", "peg_in_hole", "panel_mount"],
    ),
    ("블록을 옮기고 모듈을 도킹해 줘", ["pick_place", "module_dock"]),
]


def isolated():
    if os.getenv("ASSEMBLY_OFFLINE") != "1" or os.readlink("/proc/self/fd/0") != "/dev/null":
        raise RuntimeError("use bash scripts/offline_autonomy.sh")
    try:
        with socket.socket():
            raise RuntimeError("network guard missing")
    except PermissionError:
        pass
    for name in (
        "openai",
        "apriltag",
        "pupil_apriltags",
        "cv2.aruco",
        "assembly.apriltag",
        "assembly.tag_eval",
    ):
        if name in sys.modules:
            raise RuntimeError("prohibited dependency: " + name)


def catalog(folder):
    paths = sorted(folder.glob("*.mp4"))
    by_code = {p.name.split("_", 1)[0]: p for p in paths}
    if len(paths) != 26 or set(by_code) != set(CASES):
        raise ValueError("task folder does not match the 26 required videos")
    return {
        k: {
            "file": p.name,
            "sha256": fingerprint(p),
            "title": CASES[k].title,
            "scored": CASES[k].scored,
        }
        for k, p in by_code.items()
    }


def suite():
    if fingerprint(CHALLENGE) != PROMPT_SHA:
        raise ValueError("independent prompt file changed")
    prompts = held_out()
    challenge = json.loads(CHALLENGE.read_bytes())
    model = Model.load()
    known = set(model.metadata["training_prompts"]) | set(prompts.values())
    if len({r["prompt"] for r in challenge} - known) != 49:
        raise ValueError("prompt overlap or duplicate")
    if {r["expected"][0] for r in challenge if len(r["expected"]) == 1} != set(model.labels):
        raise ValueError("missing challenge")

    def case(group, prompt, expect, index, **params):
        return {"group": group, "prompt": prompt, "expected": expect, "index": index, **params}

    jobs = []
    for j, r in enumerate(challenge):
        jobs.append(
            case("challenge" if r["expected"] else "refuse", r["prompt"], r["expected"], 71130 + j)
        )
    for j, k in enumerate(TABLE):
        for i in range(10):
            jobs.append(case("table", prompts[k], [k], 3010 + i + j * 20))
    for i in range(10):
        jobs.append(case("pair", prompts["pair"], ["pair"], 67400 + i))
    for j, (p, plan) in enumerate(COMPOUND):
        for i in range(5):
            jobs.append(case("compound", p, plan, 4810 + 10 * j + i))
    for i, x in enumerate(
        [0.0075, -0.0075, 0.0102, -0.0102, 0.009, -0.009, 0.0115, -0.0115, 0.0085, -0.0085]
    ):
        for version in ("before", "after"):
            jobs.append(
                case(version, prompts["sensor_insert"], ["sensor_insert"], 5200 + i, handle_x=x)
            )
    for seed in (0, 8167):
        for code in CASES:
            key = "case:" + code
            jobs.append(case("reference" if not seed else "perturbed", prompts[key], [key], seed))
    return jobs


def execute(case):
    isolated()
    expected = case["expected"]
    group = case["group"]
    args = (case["prompt"], case["index"])
    if expected and expected[0] in TABLE:
        # Inventory selected by the evaluator. For table trials use distractors
        # even when the command mentions a single part.
        tray = next(t for t in TRAYS if set(expected) <= set(t))
        if group in ("before", "after"):
            tray = ("sensor_insert",)
        r = evaluate_table(
            args[0],
            tray,
            "test",
            args[1],
            path=BASE if group == "before" else DEFAULT,
            handle_x=case.get("handle_x", 0.009),
        )
    else:
        r = run(args[0], index=args[1])
    isolated()
    return {"case": case, "result": r}


def judge(row, sha):
    case, r = row["case"], row["result"]
    keys = case["expected"]
    if (
        case["prompt"] != r["requested"]
        or r["model_sha256"] != sha
        or r["index"] != case["index"]
        or type(r["steps"]) is not int
        or r["steps"] < 0
    ):
        raise ValueError("identity mismatch")
    if not keys:
        return r["success"] is False and not r["plan"] and not r["steps"] and not r["events"]
    if keys[0] in EXPLORATION:
        if (
            r["plan"] != keys
            or r["success"] is not None
            or not r["steps"]
            or r["reason"] != EXPLORATION[keys[0]]
        ):
            return False
        return None
    if r["success"] is not True:
        return False
    if r["plan"] != keys or not r["steps"] or set(r["scores"]) != set(keys):
        raise ValueError("success without a matching plan and complete scores")
    for j, key in enumerate(keys):
        s = r["scores"][key]
        if s["success"] is not True:
            raise ValueError("missing physical success")
        if key in TABLE:
            if (
                not all(s[p] for p in ("grasp", "lift", "aligned", "seated"))
                or s["stable_steps"] < 3
                or s["max_lift_mm"] < 45
                or s.get("retained_ticks", 0) < 107 * (len(keys) - 1 - j)
            ):
                raise ValueError("incomplete physical history")
        elif key == "pair":
            if s["paired_lift_s"] <= 0 or s["hold_samples"] != 26 or s["max_xy_mm"] > 1.5:
                raise ValueError("incomplete paired insertion")
        elif s["code"] != key[5:] or not s["detached"] or s["matched"] != s["needed"]:
            raise ValueError("wrong or incomplete pattern")
    if keys[0] in TABLE and [e["key"] for e in r["events"] if e["type"] == "verified"] != keys:
        raise ValueError("unobserved completion")
    return True


def summarize(rows):
    models = {"before": fingerprint(BASE), "after": fingerprint(DEFAULT)}
    spec = suite()
    if [r["case"] for r in rows] != spec:
        raise ValueError("missing, duplicated or altered trial")
    counts = {}
    failures = []
    for row in rows:
        case = row["case"]
        group = case["group"]
        key = ",".join(case["expected"])
        value = judge(row, models["before" if group == "before" else "after"])
        c = counts.setdefault(group, Counter())
        if case["expected"] and case["expected"][0] in EXPLORATION:
            c["unscored"] += 1
            c["explored"] += int(value is None)
        else:
            c["trials"] += 1
            c["passed"] += int(value is True)
            if value and group in ("perturbed", "reference"):
                elapsed = row["result"]["scores"][key]["elapsed_s"]
                c["within_120s"] += int(elapsed <= 120)
        if value is False:
            failures.append(
                {**case, "reason": row["result"]["reason"], "steps": row["result"]["steps"]}
            )
    return {"models": models, "counts": counts, "failed": failures}


def evidence(path, folder):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    files = [
        *sorted((ROOT / "assembly").glob("*.py")),
        CHALLENGE,
        DEFAULT.with_suffix(".json"),
        BASE.with_suffix(".json"),
        ROOT / "scripts/offline_autonomy.sh",
        ROOT / "scripts/airgap/sitecustomize.py",
    ]
    return {
        **summarize(rows),
        "mujoco": mujoco.__version__,
        "offline": True,
        "sources": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in files},
        "clips": catalog(folder),
        "rows": len(rows),
        "log_sha256": fingerprint(path),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, default=ROOT.parent / "task")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "results/autonomy/suite")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not 1 <= a.jobs <= 16:
        p.error("expected 1 to 16 workers")
    isolated()
    catalog(a.task)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "episodes.jsonl"
    report = a.out / "report.json"
    if not a.verify:
        cases = suite()
        if report.exists():
            raise FileExistsError(report)
        with (
            path.open("x", encoding="utf-8") as f,
            ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool,
        ):
            for i, row in enumerate(pool.map(execute, cases), 1):
                print(
                    json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True),
                    file=f,
                    flush=True,
                )
                if i % 10 == 0:
                    print(i, len(cases), flush=True)
    result = evidence(path, a.task)
    if not a.verify:
        new_log(report, result)
    elif result != json.loads(report.read_bytes()):
        raise ValueError("changed measurements, model, clips or code")
    print(json.dumps(result["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
