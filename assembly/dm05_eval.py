"""Paired language and assembly checks on held-out layouts, using real local inference."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .dm05 import OPTIONS, local_model
from .episodes import digest, write_json
from .operate import operate
from .scene import TASKS, run_root

# These variants and layouts are separate from the readout fitting set.
NEW_REQUESTS = {
    "pick_place": "A 쪽에 있는 블록을 잡아 B의 표시된 곳에 내려놓아 줘",
    "peg_in_hole": "A 위성에서 핀을 꺼내 B의 사각 구멍에 맞춰 넣어 줘",
    "part_fit": "A 위성 쪽 커넥터를 집어 B의 빈 슬롯에 끼워 주세요",
    "panel_mount": "A에 있는 태양광 패널을 들어 B의 틀에 달아 줄래",
    "satellite_join": "A 위성 본체를 통째로 들어서 B 위성의 윗면에 올려 줘",
    "module_dock": "A의 위성 모듈을 집어 B 위성의 도킹 위치에 안착해 줘",
}
HOLD_REQUESTS = {
    "pick_place": "A 쪽 블록은 B에 놓지 마세요",
    "peg_in_hole": "B의 핀을 A 위성의 구멍에 꽂아 줘",
    "part_fit": "A에서 B로 적당히 해 줄래",
    "panel_mount": "A의 커넥터를 B 슬롯에 연결해 줘",
    "satellite_join": "A에서 B로 가져가서 물을 따라 줘",
    "module_dock": "A의 모듈을 B에 도킹하고 그리고 패널을 장착해 줘",
}


def summarize_language(rows):
    positives = [r for r in rows if r["kind"] != "hold"]
    negatives = [r for r in rows if r["kind"] == "hold"]
    return {
        "requested": len(positives),
        "approved": sum(r["decision"]["allowed"] for r in positives),
        "completed": sum(r["outcome"]["success"] for r in positives),
        "should_hold": len(negatives),
        "false_approvals": sum(r["decision"]["allowed"] for r in negatives),
        "held_without_motion": sum(
            not r["decision"]["allowed"] and r["steps"] == 0 for r in negatives
        ),
        "intent_ms_p50_p95": np.percentile(
            [r["decision"]["inference_ms"] for r in rows], [50, 95]
        ).tolist(),
    }


def benchmark(root, split, start, layouts, out, policy="guided", apriltag=False):
    import torch

    if not 0 <= start < start + layouts <= 100000:
        raise ValueError("invalid layout range")
    readout = root / "checkpoints/dm05_intent.json"
    manifest = json.loads(readout.read_text())
    if digest(readout.with_suffix(".npz")) != manifest["sha256"] or manifest["gravity"] != "earth":
        raise ValueError("wrong or damaged intent readout")
    seen = {row["instruction"] for row in manifest["samples"]}
    if seen & (set(NEW_REQUESTS.values()) | set(HOLD_REQUESTS.values())):
        raise ValueError("evaluation prompts overlap the readout training set")
    dm = local_model()
    rows = []
    for task in OPTIONS:
        for index in range(start, start + layouts):
            for kind, prompt in [
                ("catalog", TASKS[task].prompt),
                ("paraphrase", NEW_REQUESTS[task]),
                ("hold", HOLD_REQUESTS[task]),
            ]:
                args = SimpleNamespace(
                    root=root,
                    task=task,
                    gravity="earth",
                    prompt=prompt,
                    policy=policy,
                    intent="adapted",
                    url=None,
                    review_url=None,
                    split=split,
                    index=index,
                    steps=None,
                    checkpoint=None,
                    headless=True,
                    apriltag=apriltag,
                )
                row = operate(args)
                if (
                    not row["decision"]
                    or row["decision"].get("revision") != dm.identity["revision"]
                ):
                    raise RuntimeError(f"no local OpenDM decision for {task}: {row['outcome']}")
                if (
                    row["decision"]["allowed"]
                    and not row.get("policy_info")
                    and not (apriltag and row["outcome"]["reason"].startswith("ValueError: tag_"))
                ):
                    raise RuntimeError(
                        f"could not load the requested action policy: {row['outcome']}"
                    )
                row["kind"] = kind
                rows.append(row)
                print(
                    "trial",
                    len(rows),
                    task,
                    kind,
                    row["steps"],
                    row["outcome"]["reason"],
                    flush=True,
                )
    summary = {
        kind: summarize_language([r for r in rows if r["kind"] == kind])
        for kind in ["catalog", "paraphrase"]
    }
    summary["all"] = summarize_language(rows)
    summary["by_task"] = {
        t: summarize_language([r for r in rows if r["task"] == t]) for t in OPTIONS
    }
    summary["by_command"] = {
        prompt: summarize_language([r for r in rows if r["request"] == prompt])
        for prompt in sorted({r["request"] for r in rows})
    }
    write_json(
        out,
        {
            "summary": summary,
            "policy": policy,
            "apriltag": apriltag,
            "layouts_per_task": layouts,
            "start": start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "trials": rows,
        },
    )
    print(out, summary["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--apriltag", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--start", type=int, default=20)
    parser.add_argument("--layouts", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--policy", choices=("guided", "validated", "aligned", "grounded"), default="guided"
    )
    args = parser.parse_args()
    root = run_root(args.root, "earth")
    benchmark(
        root,
        args.split,
        args.start,
        args.layouts,
        args.out
        or root
        / "reports"
        / f"dm05_{args.policy}_{args.split}_{args.start}_{args.layouts}{'_tags' if args.apriltag else ''}.json",
        args.policy,
        args.apriltag,
    )
