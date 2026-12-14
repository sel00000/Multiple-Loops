"""Diagnostic ablation of contact-triggered grasp welds with the original frozen controller."""

import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj

from assembly.autonomous import run
from assembly.earth_dual import PREFIX
from assembly.episodes import digest
from assembly.mission import held_out
from assembly.scene import ROOT
from assembly.transfer_cases import CASES
from assembly.unified_model import DEFAULT
from assembly.vision_motion import MotionBench
from assembly.vision_rig import Bench

OUT = ROOT / "results/autonomy/constraints.json"
SEED = 8167


@contextmanager
def no_weld():
    step = mj.mj_step
    stats = {"calls_checked": 0, "max_active_welds": 0, "jaw_loads_n": []}

    def checked(model, data, *args, **kwargs):
        welds = model.eq_type == mj.mjtEq.mjEQ_WELD
        if data.eq_active[welds].any():
            raise RuntimeError("active weld before step")
        step(model, data, *args, **kwargs)
        if data.eq_active[welds].any():
            raise RuntimeError("active weld after step")
        stats["calls_checked"] += 1

    def contact_only(rig, leg):
        loads = rig._finger_loads(leg)
        stats["jaw_loads_n"].append(loads)
        i, k = leg.hand, leg.key
        # Preserve release bookkeeping. No transform lookup or constraint activation.
        idx = rig.model.equality(PREFIX[i] + "hold_" + k).id
        rig.loads[i] = k
        rig.held = "+".join(rig.loads.values())
        return idx, rig.contacts_at(i, rig.blocks[k])

    def turn(rig, key):
        return contact_only(rig, SimpleNamespace(hand=rig.hand, key=key))

    with (
        patch.object(mj, "mj_step", checked),
        patch.object(MotionBench, "_latch", contact_only),
        patch.object(Bench, "latch", turn),
    ):
        yield stats


def trial(key):
    with no_weld() as stats:
        result = run(
            held_out()[key], index=SEED, parts=(key,) if key == "peg_in_hole" else None
        )
    if (
        result["plan"] != [key]
        or not stats["calls_checked"]
        or type(result["success"]) is not bool
    ):
        raise RuntimeError(f"Unevaluated {key}: {result}")
    print(key, result["success"], result["reason"], flush=True)
    return {"expected": key, **stats, "result": result}


def main():
    if OUT.exists() or os.environ.get("ASSEMBLY_OFFLINE") != "1":
        raise RuntimeError("Run offline with a fresh output path")
    keys = [f"case:{k}" for k, c in CASES.items() if c.scored]
    if len(keys) != 24:
        raise RuntimeError("Unexpected task count")
    sha = digest(DEFAULT)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(trial, [*keys, "peg_in_hole", "pair"]))
    if digest(DEFAULT) != sha or any(r["result"]["model_sha256"] != sha for r in rows):
        raise RuntimeError("Checkpoint mismatch")
    report = {
        "scope": "Diagnostic ablation of grasp assistance with the frozen policy. Existing pickup pressure and physical rejection criteria retained. No retraining.",
        "seed": SEED,
        "model_sha256": sha,
        "mujoco": mj.__version__,
        "catalog": dict(Counter(row["result"]["reason"] for row in rows[:24])),
        "controls": {r["expected"]: r["result"]["reason"] for r in rows[24:]},
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(report["catalog"], report["controls"])


if __name__ == "__main__":
    main()
