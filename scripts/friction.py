"""Run the cube tasks with a real 2F-85 lateral pinch in MuJoCo, with zero grasp equalities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from assembly import vision_camera as camera
from assembly.autonomous import _plan, new_log, plain, run
from assembly.cube_rebuild import Rejected
from assembly.mission import held_out
from assembly.transfer_cases import CASES
from assembly.transfer_plan import (
    HOLD,
    SHELF,
    TOL,
    blockers,
    disturb,
    physical,
    settled,
)
from assembly.unified_model import Model
from assembly.vision_motion import Leg, MotionBench, options, reachable
from assembly.vision_recovery import blue_square, socket_direction
from assembly.vision_rig import using_curves


def solve(b, observe, goal):
    # Rerank the geometric scheduler's feasible actions by overhead obstructions
    # and same-level jaw clearance. Free staging locations permit a regrasp.
    for _ in range(5 * len(goal) + 1):
        try:
            pos = observe(b, expected=goal)
        except ValueError:
            b.stow()
            pos = observe(b, expected=goal)
        if len(settled(pos, goal)) == len(goal):
            b.stow()
            return

        def rank(legs, pos=pos):
            above = 0
            spacing = 0.0
            for x in legs:
                above += sum(
                    p[2] > target[2] + 0.02 and np.linalg.norm(p[:2] - target[:2]) < 0.145
                    for target in (x.src, x.dst)
                    for k, p in pos.items()
                    if k != x.key and not (target is x.dst and k in {l.key for l in legs})
                )
                gap = max(b.clearance(x, legs, pos, j) for j in range(2))
                spacing += max(0.0, 0.093 - gap)
            return above, spacing

        choices = list(options(pos, goal, b.desired))
        height = max(0.35, max(v[2] for v in pos.values()) + 0.138)
        done = settled(pos, goal)
        if not choices or min(rank(option) for option in choices) > (0, 0.004):
            for k, point in pos.items():
                if (
                    k in done
                    or blockers(pos, k, point, 0.0)
                    or any(np.linalg.norm(point - s) < TOL for s in SHELF)
                ):
                    continue
                for shelf in SHELF:
                    if blockers(pos, k, shelf, 0.035):
                        continue
                    for hand in (int(point[1] > 0), int(point[1] <= 0)):
                        if reachable(point, hand, height) and reachable(shelf, hand, height):
                            choices.append([Leg(k, hand, point, shelf, goal[k], height)])
        for legs in sorted(choices, key=rank):
            if len(legs) == 1 or b.preflight(legs, pos):
                break
        else:
            raise Rejected("no_path")
        b.run_pair(legs, pos)
    raise Rejected("move_budget")


class FrictionArm(MotionBench):
    def __init__(self, case, index):
        self.yaw = np.zeros(2)
        self.min_load = float("inf")
        self.pressure_samples = 0
        super().__init__(replace(case, category="pinch"), seed=index)
        if len(self.hold_ids) or self.model.neq != 6:
            raise ValueError("payload equality present")

    def solve(self, side, a, seed):
        target = a.copy()
        target[3] += self.yaw[side]
        return super().solve(side, target, seed)

    def turn_to(self, angles):
        n = round(max(abs(self.yaw[i] - a) for i, a in angles.items()) / 0.014)
        if not n:
            return
        self.mode = "turn"
        now = self.yaw.copy()
        for f in np.linspace(0, 1, n + 1)[1:]:
            for i, a in angles.items():
                self.yaw[i] = now[i] + f * (a - now[i])
            self.tick({i: self.desired[i].copy() for i in angles})

    def clearance(self, x, legs, pos, axis):
        gap = 0.15
        for target in (x.src, x.dst):
            for k, p in pos.items():
                if k == x.key or (target is x.dst and k in {a.key for a in legs}):
                    continue
                if p[2] < target[2] - 0.01 or abs(p[1 - axis] - target[1 - axis]) > 0.055:
                    continue
                gap = min(gap, abs(p[axis] - target[axis]))
            if target is x.dst:
                for a in legs:
                    if a.key != x.key and abs(a.dst[1 - axis] - target[1 - axis]) < 0.055:
                        gap = min(gap, abs(a.dst[axis] - target[axis]))
        return gap

    def fingers_to(self, hands, value):
        self.mode = "close" if value >= 25 else "open"
        ids = self.grippers[hands]
        for cmd in np.linspace(self.data.ctrl[ids], np.full(len(ids), value), 11)[1:]:
            self.data.ctrl[ids] = cmd
            self.tick()
        for _ in range(9):
            self.tick()

    def crossings(self):
        super().crossings()
        if not self.loads:
            return
        for i, k in self.loads.items():
            for pads in self.fingers[i]:
                force = self.normal_load(pads, {self.blocks[k]})
                if not np.isfinite(force) or force <= 0:
                    raise Rejected("lost_pressure")
                self.pressure_samples += 1
                self.min_load = min(self.min_load, force)

    def run_pair(self, legs, pos):
        if len(legs) == 1:
            self.stow((1 - legs[0].hand,))
        hands = [x.hand for x in legs]
        self.targets = {x.hand: self.blocks[x.key] for x in legs}
        height = max(x.height for x in legs)
        above = {x.hand: np.r_[x.src[:2], height] for x in legs}
        carry = {x.hand: np.r_[x.dst[:2], height] for x in legs}
        gaps = {}
        angles = {}
        for x in legs:
            g = [self.clearance(x, legs, pos, j) for j in range(2)]
            axis = 0 if g[1] < 0.092 and g[0] > g[1] else 1
            angles[x.hand] = 0 if axis else -np.pi / 2
            gaps[x.hand] = g[axis]
        # The 85 mm hand has ~2.5 mm centering margin on an 80 mm cube.
        # Use its upper edge when the linkage cannot clear the next cube.
        z = {i: (0.0235 if gap < 0.116 else 0.001) for i, gap in gaps.items()}
        open_cmd = 14 if min(gaps.values()) < 0.091 else 0
        self.turn_to(angles)
        self.fingers_to(hands, open_cmd)
        self._sync("index", above, 18, 5)
        self._sync("approach", {x.hand: x.src + [0, 0, z[x.hand]] for x in legs}, 29, 5)
        self.fingers_to(hands, 29)
        for x in legs:
            self._finger_loads(x)
        self.loads = {x.hand: x.key for x in legs}
        self._sync("lift", above, 30, 5)
        self._sync("carry", carry, 32, 5)
        self._sync("lower", {x.hand: x.dst + [0, 0, z[x.hand] + 0.002] for x in legs}, 29, 5)
        self.loads.clear()
        self.fingers_to(hands, open_cmd)
        self._sync("withdraw", carry, 30, 3)
        self.targets.clear()
        self.target = None
        self.hand = -1
        self.moves.extend(
            {
                "key": x.key,
                "hand": x.hand,
                "src": x.src,
                "dst": x.dst,
                "time": float(self.data.time),
                "gap_mm": 1000 * gaps[x.hand],
                "wrist_yaw": angles[x.hand],
                "height_mm": 1000 * z[x.hand],
            }
            for x in legs
        )


def evaluate(prompt, index=8167, hook=None, reference=None):
    m = Model.load()
    plan = _plan(m, prompt)
    if len(plan) != 1 or not plan[0][0].startswith("case:"):
        raise ValueError("one assembly pattern required")
    code = plan[0][0][5:]
    case = CASES[code]
    if not 0 <= index < 100000:
        raise ValueError("invalid seed")
    if case.category == "buttons":

        def watch(rig):
            if rig.attached():
                raise RuntimeError("active grasp weld in button run")
            if hook:
                hook(rig)

        result = run(prompt, index=index, hook=watch, reference=reference)
        if not result["scores"]:
            raise ValueError(result["reason"])
        score = result["scores"][plan[0][0]]
        return {
            "prompt": prompt,
            "model_sha256": m.sha256,
            "code": code,
            "index": index,
            "success": result["success"],
            "reason": result["reason"],
            "phase": "buttons",
            "matched": score["matched"],
            "needed": score["needed"],
            "seconds": score["elapsed_s"],
            "welds": 0,
            "presses": score["presses"],
        }
    if reference is not None:
        from assembly.vision_task import goal_slots

        if case.category == "recovery" or not case.scored:
            raise ValueError("external goal requires a static scored pattern")
        goal = camera.estimate(camera.load_frames(reference), expected=case.start)
        case = replace(case, goal=goal_slots(case, goal))
    else:
        goal = camera.estimate(camera.goal_frames(case))
    with using_curves(m.curves()):
        b = FrictionArm(case, index)
        b.controller = hook
        reason = "success"
        event = None
        try:
            solve(b, camera.observe, goal)
            if case.category == "recovery":
                event = disturb(b, 0.010)
                for _ in range(30):
                    b.tick()
                frame = camera.capture(b)
                _, yaw = blue_square(frame)
                face = socket_direction(frame)
                if face[2] != 1 or abs(yaw) > 0.038:
                    raise Rejected("recovery_pose")
                solve(b, camera.observe, goal)
                if not np.isclose(socket_direction(camera.capture(b))[2], 1.0):
                    raise Rejected("wrong_face")
            b.mode = "verify"
            if event is not None and (
                event["shift_mm"] <= 150
                or not any(m["key"] == "B" and m["time"] > event["end"] for m in b.moves)
            ):
                raise Rejected("recovery_not_demonstrated")
            for _ in range(HOLD + 1):
                b.tick()
                if (
                    b.attached()
                    or b.loads
                    or min(b.data.xpos[b.heads, 2]) < 0.34
                    or physical(b)["matched"] != len(case.goal)
                ):
                    raise Rejected("not_stable")
        except (ValueError, Rejected) as exc:
            reason = str(exc)
        s = physical(b)
        return plain(
            {
                "prompt": prompt,
                "model_sha256": m.sha256,
                "code": code,
                "index": index,
                "success": reason == "success" if case.scored else None,
                "reason": ("paths" if not case.scored and reason == "success" else reason),
                "matched": s["matched"],
                "needed": len(case.goal),
                "disturbance": event,
                "phase": b.mode,
                "collision": b.fault,
                "seconds": round(b.data.time, 3),
                "moves": b.moves,
                "welds": len(b.hold_ids),
                "pressure_samples": b.pressure_samples,
                "min_force_n": b.min_load if b.pressure_samples else None,
            }
        )


def trial(job):
    code, seed = job
    r = evaluate(held_out()["case:" + code], seed)
    if r["code"] != code:
        raise ValueError("wrong intent")
    print(code, seed, r["reason"], r["phase"], r["matched"], r.get("collision"), flush=True)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--seed", type=int, nargs="+", default=[8167])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.seed)) != len(a.seed) or a.out.exists() or not 1 <= a.jobs <= 16:
        p.error("expected unique seeds, new output path and 1 to 16 workers")
    from assembly.unified_model import fingerprint

    source = fingerprint(Path(__file__))
    sha = Model.load().sha256
    cases = [(k, seed) for seed in a.seed for k in CASES]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(trial, cases))
    if fingerprint(Path(__file__)) != source or Model.load().sha256 != sha:
        raise ValueError("changed input")
    scored = [r for r in results if CASES[r["code"]].scored]
    if any(r["model_sha256"] != sha or r["welds"] for r in results):
        raise RuntimeError("invalid evaluation")
    new_log(
        a.out,
        {
            "rows": results,
            "passed": sum(r["success"] for r in scored),
            "total": len(scored),
            "unscored": len(results) - len(scored),
            "source": fingerprint(Path(__file__)),
            "model": Model.load().sha256,
        },
    )
