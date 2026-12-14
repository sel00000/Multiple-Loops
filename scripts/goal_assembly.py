"""Count-level goal planning over the same frozen policies and a separately supplied workcell."""

import argparse
import json
import re
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path

import numpy as np

from assembly.autonomous import _bind, _execute, _log, _observe, new_log, plain, viewer
from assembly.control import HOME
from assembly.mission import phrases
from assembly.unified_model import DEFAULT, Model
from assembly.workcell import Workcell

GOAL = re.compile(
    r"작업대(?:의)?(?:에있는)?부품(한|두|세|[123])개(?:를)?(?:모두|전부)(?:조립|장착)(?:해(?:줘|주세요)?|하세요)[.!]?"
)
COUNT = dict(zip("한두세123", (1, 2, 3, 1, 2, 3), strict=True))
# Partial assembly order when those work orders are present. The sockets
# are spatially separate. A missing body is not a prerequisite for a lone panel.
PRECEDENCE = (
    ("satellite_join", "panel_mount"),
    ("panel_mount", "part_fit"),
    ("satellite_join", "part_fit"),
)
CLAUSES = {k: v[0] for k, v in phrases().items()}


def choose(model, remaining):
    """Minimize cumulative travel until completion across valid topological orders."""
    lengths = {}
    for key in remaining:
        # The object arrived from the depth map. Decompose into a known skill
        # description and require both independent learned policies to bind it.
        _, motion = _bind(model, key, CLAUSES[key], remaining)
        path = np.vstack([HOME, motion["trajectory"][:, :3], HOME])
        lengths[key] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    candidates = []
    for order in permutations(sorted(remaining)):
        if any(
            a in order and b in order and order.index(a) > order.index(b) for a, b in PRECEDENCE
        ):
            continue
        cost = sum((len(order) - i) * lengths[k] for i, k in enumerate(order))
        candidates.append((cost, order))
    if not candidates or not remaining:
        raise ValueError("no_feasible_order")
    return list(min(candidates)[1])


def _solve(model, prompt, cell, report, hook):
    match = GOAL.fullmatch("".join(prompt.split()))
    if not match:
        raise ValueError("unsupported_global_goal")
    count = COUNT[match[1]]
    events = report["events"]
    _, seen = _observe(cell, events)
    if len(seen) != count or any(item["done"] for item in seen.values()):
        raise ValueError("inventory_mismatch")
    initial = set(seen)
    attempts = {}
    done = report["plan"]
    while len(done) < count:
        pending = {k: r for k, r in seen.items() if k not in done}
        plan = choose(model, pending)
        events.append({"type": "replan", "remaining": plan})
        key = plan[0]
        clause = CLAUSES[key]
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] > 2:
            raise ValueError("retry_limit")
        if attempts[key] == 1:
            cell.begin(key)
        first, second = _bind(model, key, clause, seen)
        path = second.pop("trajectory")
        events.append(
            {
                "type": "execute",
                "clause": clause,
                "executive": first,
                "motor": second,
                "attempt": attempts[key],
            }
        )
        _execute(cell, path, report, hook)
        _, seen = _observe(cell, events)
        if set(seen) != initial or any(not seen[k]["done"] for k in done):
            raise ValueError("changed_inventory_or_lost_placement")
        if model.executive(clause, seen)["action"] == "advance":
            done.append(key)
            events.append({"type": "verified", "key": key})
        elif seen[key]["source"][1] >= -0.055:
            raise ValueError("placement_failed")
        else:
            events.append({"type": "retry", "key": key})
    report["reason"] = "completed"


def objective(prompt, parts, index, hook=None, path=DEFAULT):
    """Only the fixture constructor and external scorer have access to parts."""
    model = Model.load(path)
    report = _log(model, prompt, index)
    cell = Workcell(tuple(parts), "test", index)
    try:
        _solve(model, prompt, cell, report, hook)
    except ValueError as exc:
        report["reason"] = str(exc)
    finally:
        cell.close()
    scores = report["scores"] = cell.results()
    if report["reason"] == "completed":
        ok = set(report["plan"]) == set(parts) == set(scores) and all(
            s["success"] for s in scores.values()
        )
        report.update(success=ok, reason="success" if ok else "incomplete_physical_goal")
    return plain(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument(
        "--world", type=Path, default=DEFAULT.parents[2] / "examples/autonomy/power.json"
    )
    p.add_argument("--index", type=int, default=9)
    p.add_argument("--out", type=Path)
    p.add_argument("--view", action="store_true")
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("new output path required")
    parts = json.loads(a.world.read_bytes())
    if not isinstance(parts, list) or not all(isinstance(k, str) for k in parts):
        p.error("expected a JSON array of physical objects")
    with ExitStack() as stack:
        r = objective(a.prompt, parts, a.index, viewer(stack, 1.5) if a.view else None)
    if a.out:
        new_log(a.out, r)
    print(json.dumps({k: v for k, v in r.items() if k != "events"}, ensure_ascii=False, indent=2))
    if not r["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
