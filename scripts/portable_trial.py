"""Replay an external list of prompts. The expected answers are never staged here."""

import argparse
import json
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from multiprocessing import get_context

from assembly.autonomous import run
from assembly.scene import ROOT


def check():
    if list((ROOT / "runs").rglob("*.npz")) != [ROOT / "runs/autonomy/unified.npz"]:
        raise RuntimeError("unexpected policy artifact")
    if any(
        (ROOT / d).exists()
        for d in ("results", "task", "runs/fit", "runs/table", "assembly/apriltag.py")
    ):
        raise RuntimeError("unexpected supplementary files")
    if any(find_spec(name) for name in ("torch", "transformers", "pyarrow", "lerobot")):
        raise RuntimeError("use minimal requirements-autonomy.txt environment")
    try:
        with socket.socket():
            raise RuntimeError("socket filter missing")
    except PermissionError:
        pass


def replay(row):
    if set(row) != {"prompt", "index"}:
        raise ValueError("unrecognized input")
    check()
    ans = run(**row)
    if {"cv2.aruco", "apriltag", "openai", "assembly.tag_eval", "assembly.apriltag"} & set(
        sys.modules
    ):
        raise RuntimeError("forbidden import")
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    check()
    queries = json.loads((ROOT / "queries.json").read_bytes())
    with (
        (ROOT / "answers.jsonl").open("x", encoding="utf-8") as stream,
        ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool,
    ):
        for i, r in enumerate(pool.map(replay, queries), 1):
            print(
                json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=True),
                file=stream,
                flush=True,
            )
            if i % 10 == 0:
                print(i, len(queries), flush=True)
