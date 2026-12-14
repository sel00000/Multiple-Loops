"""State-feedback colour planner, shelf handoffs, Lights Out and independent physical goals."""

import mujoco as mj
import numpy as np

from .cube_rebuild import Rejected
from .earth_learning import DualClone
from .transfer_cases import EDGE, solve_puzzle, world
from .transfer_rig import CHECKPOINT, REST, Bench

TOL = 0.008
HOLD = 25
SHELF = [world((c, r, 0)) for c in (0, -1.5, 1.5, -3, 3) for r in (3.52, -3.52)]


def footprint(a, b, margin=0.0):
    return np.max(abs(a[:2] - b[:2])) < EDGE + margin


def supports(goal, k):
    p = goal[k]
    return [
        i
        for i, t in goal.items()
        if abs(p[2] - t[2] - EDGE) < 1e-4 and footprint(p, t, -0.0001)
    ]


def goals(case):
    return {k: world(slot) for k, slot in case.goal.items()}


def settled(pos, goal):
    result = set()
    for k in sorted(goal, key=lambda key: goal[key][2]):
        if np.linalg.norm(pos[k] - goal[k]) <= TOL and all(
            i in result for i in supports(goal, k)
        ):
            result.add(k)
    return result


def blockers(pos, k, point, margin=0.0006):
    return [
        j
        for j, v in pos.items()
        if j != k and v[2] >= point[2] - 0.01 and footprint(v, point, margin)
    ]


def plan(pos, goal):
    done = settled(pos, goal)
    if len(done) == len(pos):
        return None, []
    candidates = []
    for k, p in pos.items():
        if k in done or blockers(pos, k, p, 0.0):
            continue
        if not blockers(pos, k, goal[k]) and set(supports(goal, k)) <= done:
            candidates.append((k, goal[k]))
    if not candidates:
        needed = {j for k in goal if k not in done for j in blockers(pos, k, goal[k])}
        for k, p in pos.items():
            if (
                k in done
                or blockers(pos, k, p, 0.0)
                or any(np.linalg.norm(p - b) < TOL for b in SHELF)
            ):
                continue
            for b in SHELF[2:]:
                if not blockers(pos, k, b, 0.004):
                    candidates.append((k, b))
        candidates.sort(key=lambda item: item[0] not in needed)
        if any(k in needed for k, _ in candidates):
            candidates = [c for c in candidates if c[0] in needed]
    if not candidates:
        raise Rejected("no_path")
    candidates.sort(key=lambda e: (e[1][2], np.linalg.norm(pos[e[0]] - e[1]), e[0]))
    return candidates[0], candidates


def swap(rig, arm):
    if rig.hand not in (-1, arm):
        rig.park_hand(rig.hand)


def transfer(rig, k, goal):
    src = rig.positions()[k]
    top = max([v[2] for v in rig.positions().values()] + [goal[2]])
    height = max(REST, top + 1.5 * EDGE + 0.027)
    reach = 0.072 if height <= 0.39 else 0.026
    routes = []
    if min(src[1], goal[1]) < -reach and max(src[1], goal[1]) > reach:
        available = [b for b in SHELF[:2] if not blockers(rig.positions(), k, b, 0.004)]
        if not available:
            raise Rejected("no_handoff")
        tmp = min(
            available, key=lambda b: np.linalg.norm(b - src) + np.linalg.norm(b - goal)
        )
        routes.append((int(src[1] > 0), tmp))
        routes.append((int(goal[1] > 0), goal))
    else:
        routes.append((int(src[1] + goal[1] > 0), goal))
    for side, dst in routes:
        swap(rig, side)
        rig.transport(k, dst, side, height)
        if np.linalg.norm(rig.positions()[k] - dst) > TOL:
            raise Rejected("placement_drift")


def disturb(rig, push_height):
    """Push the already placed blue cube along +Y. No writes to object pose or velocity."""
    rig.mode = "poke"
    k = "B"
    body = rig.bids[k]
    d = rig.data
    initial = rig.positions()[k]
    start = float(d.time)
    try:
        for _ in range(35):
            speed = d.joint("free_B").qvel[1]
            d.xfrc_applied[body, 1] = 0.112 * (
                0.83 * 9.81 + np.clip((0.35 - speed) / 0.04, -2.0, 2.7)
            )
            # Moment of the horizontal force applied at the specified height.
            d.xfrc_applied[body, 3] = (EDGE / 2 - push_height) * d.xfrc_applied[body, 1]
            rig.tick()
            if rig.positions()[k][1] - initial[1] > 0.148:
                break
    finally:
        d.xfrc_applied[body, :] = 0
    for _ in range(6):
        rig.tick()
    new = rig.positions()[k]
    return {
        "push_mm": push_height * 1000,
        "key": k,
        "time": start,
        "end": float(d.time),
        "before": initial.tolist(),
        "after": new.tolist(),
        "shift_mm": float(np.linalg.norm(new - initial) * 1000),
    }


def physical(rig):
    """Evaluate free bodies against support geometry and independent target coordinates."""
    if rig.puzzle:
        hit = rig.bits == rig.case.goal["bits"]
        return {
            "matched": int(hit.sum()),
            "bits": rig.bits.tolist(),
            "up": bool(np.max(np.abs(rig.data.qpos[-24:])) < 0.001),
        }
    pos = rig.positions()
    goal = goals(rig.case)
    pairs = {frozenset(c.geom) for c in rig.data.contact if c.dist <= 0}
    err = {}
    for k, x in pos.items():
        req = [rig.blocks[i] for i in supports(goal, k)] or [rig.surface]
        dist = float(np.linalg.norm(x - goal[k]) * 1000)
        tilt = float(
            np.rad2deg(np.arccos(np.clip(rig.data.xmat[rig.bids[k], 8], -1, 1)))
        )
        supported = all(frozenset([rig.blocks[k], g]) in pairs for g in req)
        vel = rig.data.joint("free_" + k).qvel
        still = bool(np.linalg.norm(vel[:3]) < 0.01 and np.linalg.norm(vel[3:]) < 0.1)
        err[k] = {
            "mm": dist,
            "tilt": tilt,
            "supported": supported,
            "still": still,
            "pass_": dist <= TOL * 1000 and tilt <= 5 and still and supported,
        }
    return {
        "matched": sum(v["pass_"] for v in err.values()),
        "items": err,
        "xyz": {k: v.tolist() for k, v in pos.items()},
    }


def probe(case, seed=0):
    """No target port exists. Try the literal first OreSat action for a nominal part."""
    rig = Bench(case, seed)
    rig.mode = "probe"
    m, d = rig.model, rig.data
    # Use the original rest positions of the model.
    for i, sign in enumerate((-1, 1)):
        rig.desired[i] = [0.60, sign * 0.228, 0.385]
        d.qpos[rig.qids[i]] = d.ctrl[rig.drives[i]] = rig.solve(
            i, np.r_[rig.desired[i], 0], d.ctrl[rig.drives[i]]
        )
    mj.mj_forward(m, d)
    policy = DualClone.load(CHECKPOINT)
    for phase, a in policy(0, np.zeros(4)):
        if phase == "lift":
            break
        rig.tick({0: a[:3], 1: a[4:7]})
    tips = max((rig.contacts_at(0, v) for v in rig.blocks.values()), default=0)
    down = int(np.sum(d.qpos[-24:] > 0.004)) if rig.puzzle else 0
    return {
        "code": case.code,
        "target_supported": False,
        "seed": seed,
        "first_pick_tips": tips,
        "buttons_down": down,
        "first_tcp": d.xpos[rig.heads[0]].tolist(),
        "time_s": float(d.time),
        "input": [0, 0, 0, 0],
        "reason": "not_a_button_policy"
        if rig.puzzle
        else "no_pick"
        if tips < 3
        else "requires_oresat_interface",
    }


def trial(case, seed=0, record=False, hook=None, push_height=0.010):
    rig = Bench(case, seed, record)
    budget = {}

    def observe(sim):
        if abs(sim.data.time - 120.0) < 1e-6:
            budget.update(physical(sim), time_s=float(sim.data.time), held=sim.held)
        if hook is not None:
            hook(sim)

    rig.controller = observe
    evidence = []
    poke = None
    paths = []
    sequence = []
    needed = 24 if rig.puzzle else len(case.goal)
    reason = "success"
    try:
        if rig.puzzle:
            if case.scored:
                sequence = solve_puzzle(rig.bits, case.goal["bits"])
                sequence.sort(
                    key=lambda k: (
                        k % 6 >= 3,
                        k // 6,
                        k % 6 if k // 6 % 2 == 0 else -k % 6,
                    )
                )
            else:
                sequence = np.random.default_rng(seed + 41).integers(0, 24, 12).tolist()
            for k in sequence:
                swap(rig, int(k % 6 >= 3))
                rig.press(k)
        else:
            goal = goals(case)
            for _ in range(5 * len(goal) + 1):
                pos = rig.positions()
                action, alternatives = plan(pos, goal)
                if action is None:
                    break
                if case.category == "paths":
                    paths.append(
                        {
                            "time": float(rig.data.time),
                            "candidates": [
                                (k, pos[k].tolist(), q.tolist())
                                for k, q in alternatives[:6]
                            ],
                        }
                    )
                k, dst = action
                transfer(rig, k, dst)
                if (
                    case.category == "recovery"
                    and k == "B"
                    and np.allclose(dst, goal[k])
                    and not poke
                ):
                    poke = disturb(rig, push_height)
                    if poke["shift_mm"] <= 150:
                        raise Rejected("insufficient_disturbance")
            else:
                raise Rejected("move_budget")
            if case.category == "recovery" and (
                not poke
                or not any(
                    x["key"] == "B" and x["time"] > poke["end"] for x in rig.moves
                )
            ):
                raise Rejected("recovery_not_tested")
        if rig.hand != -1:
            rig.park_hand(rig.hand)
        rig.mode = "verify"
        for j in range(HOLD + 1):
            if j:
                rig.tick()
            score = physical(rig)
            if rig.data.eq_active.any() or rig.held is not None:
                raise Rejected("still_attached")
            if min(rig.data.xpos[rig.heads, 2]) < 0.34:
                raise Rejected("hands_not_clear")
            evidence.append(score["matched"])
            if not score.get("up", True):
                raise Rejected("switch_stuck")
        if case.scored and min(evidence) != needed:
            raise Rejected("not_stable")
        if not case.scored:
            reason = "exploration" if rig.puzzle else "paths"
    except Rejected as e:
        reason = str(e)
    score = physical(rig)
    return rig, {
        "code": case.code,
        "seed": seed,
        "scored": case.scored,
        "success": (reason == "success") if case.scored else None,
        "reason": reason,
        "hand": rig.hand,
        "phase": rig.mode,
        "collision": rig.fault,
        "needed": needed,
        "time_s": float(rig.data.time),
        "state": score,
        "moves": rig.moves,
        "keys": sequence,
        "presses": rig.presses,
        "disturbance": poke,
        "history": evidence,
        "paths": paths,
        "start": {k: v.tolist() for k, v in rig.initial.items()},
        "bits0": case.start.get("bits", []),
        "check_3000": budget,
        "free_15s": [x["key"] for x in rig.presses if x["time"] <= 15.0]
        if not case.scored
        else [],
        "detached": not bool(rig.data.eq_active.any()),
    }
