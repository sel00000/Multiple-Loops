"""Frozen DexBench v1 spatial draws on a local A0912 task and success predicate."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEX = HERE.parent / "DexBench-main"
PINS = HERE / "upstream.sha256"
MODEL = "a0912_markerless"
TASKS = {
    "m1": ("peg_in_hole", "사각 핀을 집어서 구멍 안에 끝까지 넣어 주세요"),
    "m2": ("part_fit", "커넥터를 집어서 직사각형 슬롯에 단단히 끼워 주세요"),
}
CENTERS = np.array([[0.60, -0.145, 0.12], [0.60, 0.145, 0.12]])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def check_vendor(directory=DEX):
    for line in PINS.read_text().splitlines():
        sha, path = line.split("  ")
        if digest(directory / path) != sha:
            raise ValueError(f"Changed DexBench input: {path}")


check_vendor()
sys.path[:0] = [str(DEX / "source/dexbench_arena"), str(DEX / "scripts/evaluation")]
try:
    import score_benchmark_cells as scorer
    from dexbench_arena.benchmark import frozen, protocol
    from dexbench_arena.evaluation.evaluation_signature import SETTINGS_VERSION
finally:
    del sys.path[:2]

for name, module in tuple(sys.modules.items()):
    if (
        name == "score_benchmark_cells" or name.split(".")[0] == "dexbench_arena"
    ) and not Path(module.__file__).resolve().is_relative_to(DEX):
        raise ImportError(f"Unexpected DexBench module {module.__file__}")

RATE = protocol.PolicyExecution(10, 10, "none")
HORIZON = 89 + 18  # BC chunk and clearance/return segment before next image


def layout(task, draw):
    """Project the draws into a fixed-arm frame. Scale both splits identically."""
    v = draw["variations"]
    x, y, yaw = v["dexbench_rby1_wuji2_joint.base_pose"]
    if task == "m1":
        xy = np.array([v["drawer.pose"][:2], v["washer.pose"][:2]])
        scale = [0.35, 0.17]
    else:
        xy = np.array([v["plug.tape_spot"][:2], [0.0, 0.0]])
        scale = [1.6, 0.85]
    c, s = np.cos(yaw), np.sin(yaw)
    centers = CENTERS[:, :2]
    relative = (centers + xy - [x, y]) @ [[c, -s], [s, c]]
    delta = (relative - centers) * scale
    if not np.all(np.abs(delta) <= [0.055, 0.035]):
        raise ValueError("Spatial projection exceeds table envelope")
    result = CENTERS.copy()
    result[:, :2] += delta
    return result.tolist()


def load(task):
    part, _ = TASKS[task]
    env = {
        "embodiment": "local_A0912_2F85",
        "task": part,
        "episode_length_s": None,
        "rby1_control_hz": RATE.control_hz,
        "camera_polling": "on_demand",
    }
    cells = {}
    pin = frozen.pinned_path(task)
    for path, info in json.loads(pin.read_bytes()).items():
        cell = "train" if "_train/" in path else "ga_s"
        row = {
            "path": path,
            "rows": info["rows"],
            "object": Path(path).stem,
            "environment": {},
        }
        cells[cell] = {"backend": "MuJoCo", "declared": env, "rows": {path: row}}
    entry = {
        "cells": cells,
        "scoring_environment": env,
        "models": {MODEL: {"group": "community", "available": True, "label": MODEL}},
        "policy_execution": {
            "policy": RATE.policy_fields(),
            "environment": {"rby1_control_hz": RATE.control_hz},
        },
    }
    spec = {"execution_horizon": HORIZON, "tasks": {task: entry}}
    version = frozen.version_pin(spec, task, pin.read_bytes())
    if frozen.version_pin_bytes(version) != frozen.version_pin_path(task).read_bytes():
        raise ValueError(f"{task}: inconsistent v1 pin")
    sha, sources = frozen.load_frozen_set(pin, spec, task, root=DEX)
    return spec, sha, sources


def conditions():
    check_vendor()
    cases = []
    for task, (part, prompt) in TASKS.items():
        spec, _, sources = load(task)
        for cell in ("train", "ga_s"):
            rows = frozen.pinned_version_rows(spec, task, cell, "v1")
            for path, indices in rows.items():
                for row in indices:
                    draw = sources[path][row]
                    cases.append(
                        {
                            "task": task,
                            "cell": cell,
                            "path": path,
                            "row": row,
                            "draw": draw,
                            "part": part,
                            "prompt": prompt,
                            "layout": layout(task, draw),
                            "index": len(cases),
                        }
                    )
    if len(cases) != 240:
        raise ValueError("Expected 240 frozen episodes")
    return cases


def validate(record, expected, identity):
    case, result = record["case"], record["result"]
    if packed(case) != packed(expected):
        raise ValueError(f"Changed, duplicate or missing case at {expected['index']}")
    if (
        type(result["success"]) is not bool
        or type(result["steps"]) is not int
        or result["steps"] < 0
        or not isinstance(result["reason"], str)
        or result["model_sha256"] != identity["weights"]
        or result["requested"] != case["prompt"]
    ):
        raise ValueError("Invalid result, instruction or checkpoint")
    if not result["success"]:
        return
    key = case["part"]
    if result["steps"] == 0 or result["plan"] != [key]:
        raise ValueError("Claimed success on incorrect plan")
    # An independent check of the contact scorer's summary for the local arm.
    # The actual simulator replay additionally checks every serialized field.
    physical = result.get("scores", {}).get(key, {})
    if not all(
        physical.get(k) is True
        for k in ("success", "grasp", "lift", "aligned", "seated")
    ):
        raise ValueError("No physical evidence for successful insertion")
    xy_mm, angle_deg = {"peg_in_hole": (3.0, 5.0), "part_fit": (3.5, 4.0)}[key]
    if not (
        physical.get("reason") == "success"
        and type(physical["stable_steps"]) is int
        and 3 <= physical["stable_steps"] <= result["steps"]
        and physical["max_lift_mm"] >= 45.0
        and 0 <= physical["xy_mm"] <= xy_mm
        and abs(physical["z_mm"]) < 1.5
        and 0 <= physical["angle_deg"] <= angle_deg
    ):
        raise ValueError("Claimed success outside local pose or stability limits")


def score(records, identity):
    """Rebuild the declared local environment and run the unmodified v1 scorer."""
    expected = conditions()
    if len(records) != len(expected):
        raise ValueError("Wrong row count")
    for record, case in zip(records, expected):
        validate(record, case, identity)
    reports = {}
    for task in TASKS:
        spec, sha, sources = load(task)
        env = spec["tasks"][task]["scoring_environment"]
        settings = {
            "version": SETTINGS_VERSION,
            "physics": {"type": "MuJoCo", "gravity": [0, 0, -9.81]},
            "control": {"sim_dt": 0.0005, "decimation": 200},
            "episode_length_s": env["episode_length_s"],
            "terminations": {"controller": "evaluate_table"},
            "events": {"reset": "Benchmark.autodex.layout"},
            "code": identity,
            "success_criteria": {
                "local_task": env["task"],
                "predicate": "assembly.episodes.Score",
            },
            "policy": dict(
                policy_variant=MODEL,
                action_chunk_length=HORIZON,
                **RATE.policy_fields(),
            ),
        }
        episodes = {cell: {MODEL: []} for cell in ("train", "ga_s")}
        for record in records:
            case = record["case"]
            if case["task"] == task:
                episodes[case["cell"]][MODEL].append(
                    dict(
                        **case["draw"],
                        _row=case["path"],
                        replay_source_record_index=case["row"],
                        _run=f"local/{task}/{MODEL}",
                        success=record["result"]["success"],
                        environment_cfg=env,
                        evaluation_settings=settings,
                    )
                )
        report = scorer.score(spec, task, episodes, sources, sha, "v1")
        model = report["community"][MODEL]
        if not model["complete"] or any(
            c["deviations"] for c in model["cells"].values()
        ):
            raise ValueError(f"Incomplete or inconsistent local evaluation: {task}")
        reports[task] = report
    return reports
