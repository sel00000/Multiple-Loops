"""Recheck the three novel target pictures with friction only and an independent design comparison."""

from copy import copy
from dataclasses import replace

from assembly.autonomous import new_log, plain
from assembly.autonomy_eval import isolated
from assembly.mission import held_out
from assembly.scene import ROOT
from assembly.transfer_cases import CASES
from assembly.transfer_plan import physical
from assembly.unified_model import DEFAULT, fingerprint
from scripts.assemble import execute
from scripts.novel_assembly import TARGETS


def observe_goals(j, goal):
    observed = []

    def sample(b):
        if not observed:
            observed.append(b)
        if b.attached() or len(b.hold_ids):
            raise RuntimeError("grasp constraint")

    path = ROOT / f"results/autonomy/novel/reference_{j}.npz"
    answer = execute(held_out()["case:01"], index=6190 + j, reference=path, hook=sample)
    truth = {}
    if observed:
        post = copy(observed[0])
        post.case = replace(CASES["01"], goal=goal)
        truth = physical(post)
    return plain(
        {
            "passed": answer["success"] and truth.get("matched") == 4,
            "reference_sha256": fingerprint(path),
            "geometry": truth,
            "answer": answer,
        }
    )


if __name__ == "__main__":
    isolated()
    rows = [observe_goals(i, goal) for i, goal in enumerate(TARGETS)]
    new_log(
        ROOT / "results/autonomy/novel/unassisted.json",
        {"rows": rows, "sha256": fingerprint(DEFAULT)},
    )
    print("Matched", sum(r["passed"] for r in rows), len(rows))
