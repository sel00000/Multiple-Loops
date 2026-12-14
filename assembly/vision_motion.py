"""Coordinate two 2F-85 contact clutches from camera coordinates at 25 Hz."""

from copy import copy
from dataclasses import dataclass
from functools import partial
from itertools import product

import mujoco as mj
import numpy as np

from .cube_rebuild import Rejected, quat
from .earth_dual import PREFIX
from .transfer_cases import EDGE
from .transfer_plan import SHELF, TOL, blockers, footprint, settled, supports
from .vision_rig import GRIP, SPEED, Bench

# Per-control-period joint increments, below the actuator torque/damping limits.
LIMIT = SPEED
MIN_GAP = 0.129
DROP = 0.001
COMPRESSION = 0.00038


@dataclass
class Leg:
    key: str
    hand: int
    src: np.ndarray
    dst: np.ndarray
    destination: np.ndarray
    height: float

    def cost(self, origin):
        return (
            np.linalg.norm(self.src[:2] - origin[:2])
            + np.linalg.norm(self.dst[:2] - self.src[:2])
            + np.linalg.norm(self.destination[:2] - self.dst[:2])
        )


def clearance(a, b, c, d):
    """Minimum horizontal separation for two line segments with shared progress."""
    s = a[:2] - c[:2]
    v = b[:2] - d[:2] - s
    t = np.clip(-(s @ v) / max(v @ v, 1e-12), 0.0, 1.0)
    return np.linalg.norm(s + t * v)


def jaw_offsets(legs, pos):
    """Keep the 2F-85 couplers away from taller neighbours at either endpoint."""
    offsets = {}
    moving = {leg.key for leg in legs}
    for leg in legs:
        # In the downward wrist frame the jaws close along world Y. The
        # coupler reaches 62 mm sideways at the height of the next cube.
        # Keep both pad tips on the top face while shifting the tool centre.
        lo, hi = -0.0175, 0.0175
        for point in (leg.src, leg.dst):
            for k, other in pos.items():
                if k in moving:
                    continue
                x, y, z = other - point
                if z < EDGE / 2 or abs(x) > EDGE / 2 + 0.020:
                    continue
                if y < 0:
                    lo = max(lo, y + EDGE / 2 + 0.0635)
                else:
                    hi = min(hi, y - EDGE / 2 - 0.0635)
        if lo > hi:
            raise Rejected("jaw_clearance")
        offsets[leg.hand] = np.array([0.0, np.clip(0.0, lo, hi), 0.0])
    return offsets


def reachable(point, side, height):
    # Conservative inner bound from a grid of IK solutions on this bench.
    if not 0.32 <= height <= 0.53:
        return False
    reach = min(0.198, 0.115 - 1.4 * (point[0] - 0.88))
    return point[1] * (1 - 2 * side) < reach


def candidates(pos, goal):
    """Joint rounds can vacate a blocked target before either destination is filled."""
    done = settled(pos, goal)
    top = max(x[2] for x in pos.values())
    sources = [
        k for k in sorted(pos) if k not in done and not blockers(pos, k, pos[k], 0.0)
    ]
    blocked = {k: set(blockers(pos, k, goal[k])) for k in goal if k not in done}
    needed = set().union(*blocked.values())
    for k in sources:
        src = pos[k]
        dst = goal[k]
        h = max(0.350, max(top, dst[2]) + 0.138)
        sides = [i for i in range(2) if reachable(src, i, h) and reachable(dst, i, h)]
        ready = set(supports(goal, k)) <= done and len(blocked[k]) <= 1
        if ready:
            for i in sides:
                yield Leg(k, i, src, dst, dst, h), blocked[k]
        relay = not sides and ready
        unblock = k in needed and (not ready or bool(blocked[k]))
        if not (relay or unblock) or any(np.linalg.norm(src - b) < TOL for b in SHELF):
            continue
        for via in SHELF:
            if blockers(pos, k, via, 0.004):
                continue
            if not any(reachable(via, i, h) and reachable(dst, i, h) for i in range(2)):
                continue
            for i in range(2):
                if reachable(src, i, h) and reachable(via, i, h):
                    yield Leg(k, i, src, via, dst, h), set()


def options(pos, goal, origins):
    """Prioritize final placements, minimizing elapsed travel of simultaneous legs."""
    legs = list(candidates(pos, goal))
    singles = []
    pairs = []
    for leg, children in legs:
        if not children:
            cost = leg.cost(origins[leg.hand])
            singles.append(((leg.dst is not leg.destination, leg.dst[2], cost), [leg]))
    for (a, aa), (b, bb) in product(
        (x for x in legs if x[0].hand == 0), (x for x in legs if x[0].hand == 1)
    ):
        if (
            a.key == b.key
            or aa - {b.key}
            or bb - {a.key}
            or footprint(a.dst, b.dst, 0.002)
        ):
            continue
        if min(b.src[1] - a.src[1], b.dst[1] - a.dst[1]) < -0.012:
            continue
        if clearance(a.src, a.dst, b.src, b.dst) < MIN_GAP:
            continue
        if clearance(origins[0], a.src, origins[1], b.src) < MIN_GAP:
            continue
        costs = [x.cost(origins[x.hand]) for x in (a, b)]
        count = sum(x.dst is x.destination for x in (a, b))
        pairs.append(((-count, max(costs), sum(costs)), [a, b]))
    pairs.sort(key=lambda x: x[0])
    singles.sort(key=lambda x: x[0])
    for n in (2, 1):
        for score, legs in pairs:
            if score[0] == -n:
                yield legs
    for score, legs in singles:
        if not score[0]:
            yield legs
    if any(not score[0] for score, _ in singles):
        return
    for score, legs in pairs[:8]:
        if score[0] == 0:
            yield legs
    for score, legs in singles:
        if score[0]:
            yield legs


def allocate(pos, goal, origins, preflight=None):
    for legs in options(pos, goal, origins):
        if len(legs) == 1 or preflight is None or preflight(legs):
            return legs
    raise Rejected("no_path")


class MotionBench(Bench):
    """One shared MuJoCo clock, with per-arm target and attachment bookkeeping."""

    def __init__(self, case, seed=0, record=False):
        self.targets = {}
        self.loads = {}
        self.parallel_ticks = 0
        self.dual_hold_ticks = 0
        self.handoffs = 0
        self.rounds = []
        self.timeseries = []
        self._joint_refs = None
        self._ghost = None
        super().__init__(case, seed, record)

    def preflight(self, legs, pos=None):
        """Sweep arm meshes on a scratch model before issuing paired movements."""
        if self._ghost is None:
            model = copy(self.model)
            model.geom_margin[self.armgeom >= 0] += 0.009
            self._ghost = model, mj.MjData(model)
        m, d = self._ghost
        # Include the actual linkage angles of both hands in the clearance sweep.
        d.qpos[:] = self.data.qpos
        h = max(x.height for x in legs)
        p = np.array([x.src for x in legs])
        q = np.array([x.dst for x in legs])
        if pos is not None:
            try:
                offsets = jaw_offsets(legs, pos)
            except Rejected:
                return False
            for x in legs:
                p[x.hand] += offsets[x.hand]
                q[x.hand] += offsets[x.hand]
        p[:, 2] += EDGE / 2
        q[:, 2] += EDGE / 2
        index = p.copy()
        carry = q.copy()
        index[:, 2] = h
        carry[:, 2] = h
        # The mesh sweep follows the same shared progress used by _sync.
        # Reversing the descent covers the vertical lift and withdrawal.
        joints = self.data.ctrl[self.drives].copy()
        src = self.desired
        for dst in (index, p, index, carry, q, carry, self.park):
            steps = max(
                1, int(np.ceil(np.max(np.linalg.norm(dst - src, axis=1)) / 0.036))
            )
            for t in np.arange(1, steps + 1) / steps:
                points = src + (dst - src) * t
                for i in range(2):
                    try:
                        joints[i] = self.solve(i, np.r_[points[i], 0.0], joints[i])
                    except Rejected:
                        return False
                d.qpos[self.qids] = joints
                mj.mj_fwdPosition(m, d)
                if d.ncon:
                    arm = self.armgeom[d.contact.geom]
                    if (arm.sum(axis=1) == 1).any():
                        return False
            src = dst
        return True

    def solve(self, side, a, seed):
        # Let the shared integrator execute both interpolated joint references
        # within a single control step, preserving substep contact checks.
        if self._joint_refs is not None:
            return self._joint_refs[side]
        return super().solve(side, a, seed)

    def tick(self, cmd=None, qref=None):
        before = self.data.ctrl[self.drives].copy()
        super().tick(cmd, qref)
        moving = np.max(np.abs(self.data.ctrl[self.drives] - before), axis=1) > 1e-8
        self.parallel_ticks += int(all(moving))
        self.dual_hold_ticks += int(len(self.loads) == 2)
        if self.record:
            self.timeseries.append(
                (
                    self.loads.get(0, ""),
                    self.loads.get(1, ""),
                    bool(moving[0]),
                    bool(moving[1]),
                )
            )

    def crossings(self):
        if not self.targets:
            return super().crossings()
        d = self.data
        if not d.ncon:
            return
        x, y = d.contact.geom.T
        ax, ay = self.armgeom[x], self.armgeom[y]
        for j in np.flatnonzero(ax != ay):
            a, b = x[j], y[j]
            if ax[j] >= 0 and ay[j] >= 0:
                self.fault = [
                    self.model.body(self.model.geom_bodyid[v]).name for v in (a, b)
                ]
                raise Rejected("arm_collision")
            if ax[j] < 0:
                a, b = b, a
            side = self.armgeom[a]
            if a not in self.pads[side] or b != self.targets.get(side):
                self.fault = [self.model.geom(int(g)).name for g in (a, b)]
                raise Rejected("unintended_contact")

    def _sync(self, phase, goals, ticks, wait=0):
        if not goals:
            return
        self.mode = phase
        self.hand = next(iter(goals)) if len(goals) == 1 else -1
        self.target = self.targets.get(self.hand)
        origins = {i: self.desired[i].copy() for i in goals}
        length = max(np.linalg.norm(goals[i] - origins[i]) for i in goals)
        n = max(ticks, int(np.ceil(length / 0.022)))
        # Time parameterization uses one common clock for the independently
        # calculated joint paths. Distribute unused fractions of each 40 ms
        # interval across the phase rather than rounding every knot separately.
        u = self.curve[0, phase]
        knots = np.interp(np.linspace(0, len(u) - 1, n + 1), np.arange(len(u)), u)
        controls = [self.data.ctrl[self.drives].copy()]
        timing = [0.0]
        for t in knots[1:]:
            prev = controls[-1]
            q = prev.copy()
            for i, p in goals.items():
                pt = origins[i] + (p - origins[i]) * t
                q[i] = self.solve(i, np.r_[pt, 0.0], prev[i])
            duration = max(1.0, np.max(np.abs(q - prev) / LIMIT))
            if duration > 20:
                raise Rejected("singular_step")
            # Retain whole 40 ms intervals for event-sensitive press/push trials.
            if self.puzzle or self.case.category == "recovery":
                duration = np.ceil(duration)
            timing.append(timing[-1] + duration)
            controls.append(q)
        n = int(np.ceil(timing[-1]))
        times = np.linspace(0, timing[-1], n + 1)[1:]
        # Open the jaws above the work area, then return to the calibrated
        # contact width early in descent. Recovery rolls and button presses
        # use their own fixed contact geometry throughout the trial.
        adjust = (
            not self.puzzle
            and self.case.category not in ("recovery", "pinch")
            and phase in ("index", "approach")
        )
        if adjust:
            ids = self.grippers[list(goals)]
            initial = self.data.ctrl[ids].copy()
            width = GRIP - 44.0 if phase == "index" else GRIP
        for t in times:
            j = min(len(controls) - 1, np.searchsorted(timing, t))
            alpha = (t - timing[j - 1]) / (timing[j] - timing[j - 1])
            tpos = knots[j - 1] + alpha * (knots[j] - knots[j - 1])
            points = {i: origins[i] + (p - origins[i]) * tpos for i, p in goals.items()}
            q = controls[j - 1] + alpha * (controls[j] - controls[j - 1])
            self._joint_refs = {i: q[i] for i in goals}
            try:
                if adjust:
                    progress = min(
                        1.0, (t / timing[-1]) * (2.5 if phase == "approach" else 1.0)
                    )
                    u = progress**2 * (3 - 2 * progress)
                    self.data.ctrl[ids] = initial + u * (width - initial)
                self.tick(points)
            finally:
                self._joint_refs = None
        for _ in range(wait):
            self.tick()

    def _finger_loads(self, leg):
        """Require independent positive pressure from both jaws on this part."""
        i, k = leg.hand, leg.key
        g = self.blocks[k]
        if i in self.loads or k in self.loads.values() or not self.bilateral(i, g):
            raise Rejected("missed_pick")
        forces = [self.normal_load(pads, {g}) for pads in self.fingers[i]]
        if not all(np.isfinite(f) and f > 0 for f in forces):
            raise Rejected("missed_pick")
        return [float(f) for f in forces]

    def _latch(self, leg):
        self._finger_loads(leg)
        i, k = leg.hand, leg.key
        m, d = self.model, self.data
        tips = self.contacts_at(i, self.blocks[k])
        # Contact-clutch calibration belongs to the simulator. The motion
        # generator uses sensor coordinates and a fixed pad depth throughout.
        idx = m.equality(PREFIX[i] + "hold_" + k).id
        x, r = self.pose(self.heads[i])
        y, s = self.pose(self.bids[k])
        m.eq_data[idx, 3:6] = r.T @ (y - x)
        m.eq_data[idx, 6:10] = quat(r.T @ s)
        d.eq_active[idx] = True
        self.loads[i] = k
        self.held = "+".join(self.loads.values())
        return idx, tips

    def stow(self, sides=(0, 1)):
        self._sync(
            "park",
            {
                i: self.park[i]
                for i in sides
                if np.linalg.norm(self.desired[i] - self.park[i]) > 1e-6
            },
            15,
            2,
        )
        self.hand = -1
        self.target = None

    def run_pair(self, legs, pos):
        """One or two pick, carry, release cycles driven by the same clock."""
        if (
            len(legs) not in (1, 2)
            or len({x.hand for x in legs}) != len(legs)
            or len({x.key for x in legs}) != len(legs)
            or any(x.hand not in (0, 1) or x.key not in self.blocks for x in legs)
        ):
            raise Rejected("invalid_assignment")
        if (
            len(legs) == 2
            and clearance(legs[0].src, legs[0].dst, legs[1].src, legs[1].dst) < MIN_GAP
        ):
            raise Rejected("crossing_payloads")
        if self.attached() or self.loads:
            raise Rejected("still_attached")
        offsets = jaw_offsets(legs, pos)
        start = float(self.data.time)
        moving = self.parallel_ticks
        dual = self.dual_hold_ticks
        if len(legs) == 1:
            a = legs[0]
            other = 1 - a.hand
            hold = self.desired[other]
            if (
                min(
                    (hold[1] - p[1]) * (1 - 2 * a.hand)
                    for p in (self.desired[a.hand], a.src, a.dst)
                )
                < 0.265
            ):
                self.stow((other,))
        self.targets = {x.hand: self.blocks[x.key] for x in legs}
        picks = {
            x.hand: x.src + offsets[x.hand] + [0, 0, EDGE / 2 - COMPRESSION]
            for x in legs
        }
        height = max(x.height for x in legs)
        above = {i: np.r_[p[:2], height] for i, p in picks.items()}
        self._sync("index", above, 14, 2)
        self._sync("approach", {i: p + [0, 0, 0.013] for i, p in picks.items()}, 15)
        self._sync("touch", picks, 12, 3)
        # Check both hands before activating either clutch. A failed second
        # pickup must never leave a part attached to the first hand.
        loads = {x.hand: self._finger_loads(x) for x in legs}
        grips = {x.hand: self._latch(x) for x in legs}
        self._sync("lift", above, 16, 5)
        lifts = {x.hand: self.data.xpos[self.bids[x.key], 2] - x.src[2] for x in legs}
        if min(lifts.values()) < 0.04:
            raise Rejected("not_lifted")
        dst = {
            x.hand: x.dst + offsets[x.hand] + [0, 0, EDGE / 2 - COMPRESSION + DROP]
            for x in legs
        }
        carry = {i: np.r_[p[:2], height] for i, p in dst.items()}
        self._sync("carry", carry, 17, 5)
        near = any(
            other != a.key
            and abs(p[2] - a.dst[2]) < 0.03
            and footprint(p, a.dst, 0.022)
            for a in legs
            for other, p in pos.items()
        )
        self._sync(
            "lower",
            {i: p + [0, 0, 0.014] for i, p in dst.items()},
            64 if near else 15,
            4,
        )
        self._sync("fit", dst, 13, 2)
        release = {x.hand: self.data.xpos[self.bids[x.key]].copy() for x in legs}
        if any(np.linalg.norm(release[x.hand] - x.dst) > 0.006 for x in legs):
            raise Rejected("missed_drop")
        for idx, _ in grips.values():
            self.data.eq_active[idx] = False
        self.loads.clear()
        self.held = None
        self._sync("withdraw", carry, 18, 1)
        self.targets.clear()
        self.target = None
        self.hand = -1
        for x in legs:
            i = x.hand
            previous = next(
                (m["hand"] for m in reversed(self.moves) if m["key"] == x.key), i
            )
            self.handoffs += int(i != previous)
            self.moves.append(
                {
                    "key": x.key,
                    "hand": i,
                    "tips": grips[i][1],
                    "forces_n": loads[i],
                    "jaw_offset_mm": float(1000 * offsets[i][1]),
                    "lift_mm": float(lifts[i] * 1000),
                    "src": x.src.tolist(),
                    "dst": x.dst.tolist(),
                    "release": release[i].tolist(),
                    "settled": self.data.xpos[self.bids[x.key]].tolist(),
                    "time": float(self.data.time),
                }
            )
        self.rounds.append(
            {
                "start": start,
                "end": float(self.data.time),
                "keys": [x.key for x in legs],
                "hands": [x.hand for x in legs],
                "parallel_ticks": self.parallel_ticks - moving,
                "dual_hold_ticks": self.dual_hold_ticks - dual,
            }
        )


def solve(rig, observe, goal):
    """Dispatch each group from a fresh image. No access to the reference goal."""

    def valid(points):
        if not points or any(
            np.shape(v) != (3,) or not np.isfinite(v).all() for v in points.values()
        ):
            raise Rejected("invalid_observation")

    valid(goal)
    for _ in range(5 * len(goal) + 1):
        try:
            pos = observe(rig)
            if set(pos) != set(goal):
                raise Rejected("missing_detection")
        except ValueError as exc:
            if np.allclose(rig.desired, rig.park) or str(exc) not in {
                "missing_detection",
                "cube_occluded",
                "unmatched inventory",
                "no_targets",
            }:
                raise
            # The wrist may occlude a previously seen face. Re-image after
            # physically moving both arms clear, without extrapolating a pose.
            rig.stow()
            pos = observe(rig)
            if set(pos) != set(goal):
                raise Rejected("missing_detection") from exc
        valid(pos)
        if len(settled(pos, goal)) == len(goal):
            rig.stow()
            return
        legs = allocate(pos, goal, rig.desired, partial(rig.preflight, pos=pos))
        rig.run_pair(legs, pos)
    raise Rejected("move_budget")
