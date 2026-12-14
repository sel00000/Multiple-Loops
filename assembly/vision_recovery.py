"""Contact-triggered and image-guided recovery demonstrations for the 08 disturbance task."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from . import vision_camera as camera
from .control import DOWN
from .cube_rebuild import Rejected
from .earth_dual import TURN
from .transfer_cases import DECK, EDGE, PALETTE
from .transfer_plan import HOLD, disturb, physical, plan
from .vision_motion import Leg, MotionBench, reachable, solve
from .vision_rig import SPEED, socket_recovery

# The pad centre is on the face. The small compression is the same as during a
# normal pickup. A turn is made with the same wrist above a free part of the deck.
HALF = EDGE / 2
PAD = HALF - 0.00038
ROLL = np.deg2rad(70)
ZONE = np.array([0.550, 0.330])
FRONT_ZONE = np.array([0.735, 0.35])
SIDE = 1
NEUTRAL = Rotation.from_euler("z", TURN[SIDE]).as_matrix() @ DOWN


def _side_axis(frames, center):
    """Roll the measured workpiece axis toward +Z."""
    if socket_recovery():
        normal = socket_direction(frames)
        if normal[2]:
            raise Rejected("unknown_roll_axis")
        return np.cross(normal, [0.0, 0.0, 1.0])
    votes = np.zeros(4, dtype=int)
    normals = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    for frame in frames:
        white = np.min(frame.rgb, axis=2) > 220
        black = np.max(frame.rgb, axis=2) < 32
        y, x = np.nonzero(white | black)
        points = frame.xyz(y, x) - center
        points[black[y, x]] *= -1
        # Vote for the expected bright mark, or the diametrically opposed dark mark.
        points = points[np.max(np.abs(points), axis=1) < 0.05]
        for i, normal in enumerate(normals):
            votes[i] += np.count_nonzero(
                np.linalg.norm(points - HALF * normal, axis=1) < 0.009
            )
    if votes.max() < 4 or np.count_nonzero(votes > 0) > 1:
        raise Rejected("unknown_roll_axis")
    return np.cross(normals[votes.argmax()], [0.0, 0.0, 1.0])


def blue_square(frames):
    """Fit the smallest planar bounding square modulo a quarter turn."""
    points = camera._point_groups(frames).get(tuple(PALETTE).index("B"))
    if points is None or len(points) < 60:
        raise Rejected("missing_blue")
    xy = points[:, :2]
    if np.min(np.ptp(xy, axis=0)) < 0.06:
        raise Rejected("blue_occluded")
    hull = xy[ConvexHull(xy).vertices]
    delta = hull - np.roll(hull, 1, axis=0)
    best = np.inf
    for angle in np.arctan2(delta[:, 1], delta[:, 0]):
        yaw = (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4
        rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
        pts = hull @ rotation
        error = np.max(np.abs(np.ptp(pts, axis=0) - EDGE))
        if error < best:
            best = error
            midpoint = (pts.min(axis=0) + pts.max(axis=0)) / 2
            center = np.r_[rotation @ midpoint, DECK + HALF]
            heading = yaw
    if best > 0.003:
        raise Rejected("uncertain_heading")
    return center, float(heading)


def socket_direction(frames):
    """Infer the insertion face from measured relief of the two socket floors.

    Axis labels refer to table axes after undoing yaw modulo a quarter turn.
    Refuse a plain cube or conflicting depths, even when the center is visible.
    """
    camera._validate(frames)
    center, heading = blue_square(frames)
    points = camera._point_groups(frames)[tuple(PALETTE).index("B")]
    aligned = (points - center) @ Rotation.from_euler("z", heading).as_matrix()
    directions = set()
    for i in range(3):
        transverse = np.max(np.abs(np.delete(aligned, i, axis=1)), axis=1)
        for side in (-1, 1):
            depth = HALF - side * aligned[:, i]
            rim = (
                (transverse >= 0.023) & (transverse <= 0.037) & (np.abs(depth) < 0.002)
            )
            if np.count_nonzero(rim) < 12:
                continue
            # The 3 mm guard band excludes the side walls of the opening.
            inside = (transverse < 0.017) & (depth > 0.002) & (depth < 0.015)
            for sign, nominal in ((1, 0.012), (-1, 0.005)):
                if np.count_nonzero(inside & (np.abs(depth - nominal) < 0.0015)) >= 8:
                    directions.add((i, side * sign))
    if len(directions) != 1:
        raise Rejected("socket_occluded_or_ambiguous")
    index, sign = directions.pop()
    return np.eye(3)[index] * sign


class RecoveryRig(MotionBench):
    """Record pre-action observations and joint commands on the simulator clock."""

    def __init__(self, case, seed, record, observe):
        self.expert = {}
        self.events = []
        self.seen = np.zeros((len(case.start), 3))
        self.seen_at = None
        self.blue_face = -2
        self.observer = observe
        self.obstacles = {}
        self.correcting = False
        self.budget = {}
        super().__init__(case, seed, record)

    def event(self, kind, **data):
        self.events.append({"type": kind, "time": float(self.data.time), **data})

    def read(self, inspect=False):
        if self.observer is None:
            frames = camera.capture(self)
            xyz = camera.estimate(frames)
        else:
            xyz = self.observer(self)
        if set(xyz) != set(self.bids):
            raise Rejected("missing_detection")
        self.seen = np.stack([xyz[k] for k in self.bids])
        if self.seen.shape != (len(self.bids), 3) or not np.isfinite(self.seen).all():
            raise Rejected("invalid_observation")
        self.seen_at = float(self.data.time)
        if inspect:
            if self.observer is not None:
                frames = camera.capture(self)
            face = (
                socket_direction(frames)[2]
                if socket_recovery()
                else camera.orientation(frames, xyz["B"])
            )
            self.blue_face = int(face)
            self.event("face", face=int(face), center=xyz["B"].tolist())
        return xyz

    def crossings(self):
        super().crossings()
        # Only prop-to-prop contacts during the external injection are classified
        # as a blockage. All ordinary unintended robot contacts still reject.
        if self.mode != "poke" or socket_recovery():
            return
        blue = self.blocks["B"]
        for c in self.data.contact:
            if c.dist > 0 or blue not in c.geom:
                continue
            other = int(c.geom[0] if c.geom[1] == blue else c.geom[1])
            if other in self.names and other not in self.obstacles:
                self.obstacles[other] = self.names[other]
                self.event("collision", key=self.names[other])

    def tick(self, cmd=None, qref=None):
        d = self.data
        if self.record:
            sample = {
                "seconds": float(d.time),
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "previous_ctrl": d.ctrl.copy(),
                "active": d.eq_active.copy(),
                "held": self.held or "",
                "arm": self.hand,
                "phase": self.mode,
                "wrench": d.xfrc_applied[self.bids["B"]].copy(),
                "recovery": self.correcting,
                "seen_xyz": self.seen.copy(),
                "seen_age": -1.0
                if self.seen_at is None
                else float(d.time) - self.seen_at,
                "face": self.blue_face,
            }
            # Preserve the unrounded knot before MuJoCo's 20 substeps. The
            # endpoint actually written can differ by a few least-significant bits.
            requested = d.ctrl.copy()
            if cmd is not None:
                for side in cmd:
                    requested[self.drives[side]] = (
                        qref if qref is not None else self._joint_refs[side]
                    )
            sample["ctrl"] = requested
        super().tick(cmd, qref)
        if self.record:
            for k, v in sample.items():
                self.expert.setdefault(k, []).append(v)
        if abs(d.time - 120) < 1e-6:
            self.budget.update(physical(self), time_s=float(d.time), held=self.held)

    def rotate_path(self, phase, start, finish, old, angle, n, settle):
        """Interpolate the virtual cube centre, then rotate the wrist around it."""
        self.mode = phase
        for s in np.linspace(0, 1, n + 1)[1:]:
            t = s**3 * (10 - 15 * s + 6 * s**2)
            rot = Rotation.from_rotvec(
                self.roll_axis * (old + t * (angle - old))
            ).as_matrix()
            xyz = start + t * (finish - start) + rot[:, 2] * PAD
            q = self.data.ctrl[self.drives[SIDE]].copy()
            dq = self.solve_rotation(SIDE, xyz, rot @ NEUTRAL, q) - q
            count = max(1, int(np.ceil(np.max(np.abs(dq) / SPEED))))
            if count > 20:
                raise Rejected("singular_step")
            for j in range(1, count + 1):
                self.tick({SIDE: xyz}, q + dq * (j / count))
        for _ in range(settle):
            self.tick()

    def quarter_turn(self, xyz, axis):
        """Roll the cube past its balance point, release, and let gravity finish."""
        self.roll_axis = axis
        zone = ZONE if axis[1] else FRONT_ZONE
        if any(
            np.max(np.abs(p[:2] - zone)) < 0.095 for k, p in xyz.items() if k != "B"
        ):
            raise Rejected("roll_zone_occupied")
        self.stow()
        d = self.data
        start = float(d.time)
        self.hand = SIDE
        self.target = self.blocks["B"]
        self.targets = {SIDE: self.target}
        src = xyz["B"]
        pick = src + [0, 0, PAD]
        above = np.r_[pick[:2], 0.320]
        self.move("index", above, 14, 2)
        self.move("approach", pick + [0, 0, 0.013], 15)
        self.move("touch", pick, 12, 3)
        self.turn_forces = self._finger_loads(SimpleNamespace(hand=SIDE, key="B"))
        idx, tips = self.latch("B")
        self.loads[SIDE] = "B"
        self.move("lift", above, 16, 5)
        dz = d.xpos[self.bids["B"], 2] - src[2]
        if dz < 0.040:
            raise Rejected("not_lifted")
        self.move("carry", np.r_[zone, 0.320], 17, 5)
        top = np.r_[zone, 0.320 - PAD]
        mid = np.r_[zone, 0.212]
        # For a rotated square the support height is h (cos a + sin a).
        # Release 1.4 mm above this height with only gravity and deck contact.
        bottom = np.r_[zone, DECK + HALF * (np.sin(ROLL) + np.cos(ROLL)) + 0.0014]
        self.event("roll_begin", axis=axis.tolist())
        self.rotate_path("roll", top, mid, 0.0, ROLL, 60, 5)
        self.rotate_path("lower", mid, bottom, ROLL, ROLL, 32, 7)
        release = d.xpos[self.bids["B"]].copy()
        if np.linalg.norm(release - bottom) > 0.006:
            raise Rejected("roll_alignment")
        d.eq_active[idx] = False
        self.held = None
        self.loads.clear()
        self.blue_face = -2
        self.event("roll_release")
        away = bottom + 0.045 * Rotation.from_rotvec(ROLL * axis).as_matrix()[:, 2]
        raised = away + [0, 0, 0.10]
        self.rotate_path("withdraw", bottom, away, ROLL, ROLL, 12, 1)
        self.rotate_path("withdraw", away, raised, ROLL, ROLL, 25, 6)
        self.rotate_path("level", raised, top, ROLL, 0.0, 45, 12)
        self.log_turn(start, src, tips, dz, bottom, release, "roll")

    def log_turn(self, start, src, tips, dz, bottom, release, kind):
        d = self.data
        self.targets.clear()
        self.target = None
        self.hand = -1
        self.moves.append(
            {
                "key": "B",
                "hand": SIDE,
                "tips": tips,
                "forces_n": self.turn_forces,
                "lift_mm": float(dz * 1000),
                "src": src.tolist(),
                "dst": bottom.tolist(),
                "release": release.tolist(),
                "settled": d.xpos[self.bids["B"]].tolist(),
                "time": float(d.time),
                "turn": kind,
            }
        )
        self.rounds.append(
            {
                "start": start,
                "end": float(d.time),
                "keys": ["B"],
                "hands": [SIDE],
                "parallel_ticks": 0,
                "dual_hold_ticks": 0,
            }
        )
        self.stow()

    def after_push(self):
        # The standard estimator assumes table-aligned cuboids. If an isolated
        # cube has yawed outside pad clearance, square it up before re-reading.
        if not self.obstacles:
            frames = camera.capture(self)
            src, yaw = blue_square(frames)
            if abs(yaw) > np.deg2rad(7.5):
                self.seen[list(self.bids).index("B")] = src
                self.seen_at = float(self.data.time)
                self.blue_face = (
                    int(socket_direction(frames)[2])
                    if socket_recovery()
                    else camera.orientation(frames, src)
                )
                self.event("yaw", degrees=float(np.rad2deg(yaw)), center=src.tolist())
                self.square_blue(src, yaw)
        return self.read(inspect=True)

    def square_blue(self, src, yaw):
        self.stow()
        d = self.data
        start = float(d.time)
        self.roll_axis = np.array([0.0, 0.0, 1.0])
        self.hand = SIDE
        self.target = self.blocks["B"]
        self.targets = {SIDE: self.target}
        above = np.r_[src[:2], 0.320 - PAD]
        self.move("index", above + [0, 0, PAD], 14, 2)
        self.rotate_path("level", above, above, 0.0, yaw, 24, 5)
        self.rotate_path("approach", above, src + [0, 0, 0.013], yaw, yaw, 32, 3)
        self.rotate_path("touch", src + [0, 0, 0.013], src, yaw, yaw, 14, 4)
        self.turn_forces = self._finger_loads(SimpleNamespace(hand=SIDE, key="B"))
        idx, tips = self.latch("B")
        self.loads[SIDE] = "B"
        self.rotate_path("lift", src, above, yaw, yaw, 36, 5)
        dz = d.xpos[self.bids["B"], 2] - src[2]
        if dz < 0.04:
            raise Rejected("not_lifted")
        self.rotate_path("level", above, above, yaw, 0.0, 24, 5)
        self.move("lower", src + [0, 0, PAD + 0.015], 24, 3)
        self.move("fit", src + [0, 0, PAD + 0.001], 14, 3)
        release = d.xpos[self.bids["B"]].copy()
        if np.linalg.norm(release - src) > 0.006:
            raise Rejected("yaw_alignment")
        d.eq_active[idx] = False
        self.held = None
        self.loads.clear()
        self.move("withdraw", above + [0, 0, PAD], 18, 1)
        self.log_turn(start, src, tips, dz, src, release, "yaw")

    def right_blue(self, xyz):
        if self.blue_face == 1:
            return
        if self.blue_face == -1:
            self.event("inversion")
            expected_faces = (0, 1)
        else:
            self.event("sideways")
            expected_faces = (1,)
        for expected in expected_faces:
            axis = (
                np.array([0.0, 1.0, 0.0])
                if self.blue_face == -1
                else _side_axis(camera.capture(self), xyz["B"])
            )
            self.quarter_turn(xyz, axis)
            xyz = self.read(inspect=True)
            if self.blue_face != expected:
                raise Rejected("turn_incomplete")
        self.event("upright")

    def place(self, goal, keys):
        partial = self.read().copy()
        for k in keys:
            partial[k] = goal[k]
        solve(self, lambda rig: rig.read(), partial)

    def clear(self, goal):
        # When two cubes touch, noisy RGB-D boxes can overlap by a fraction of
        # a millimetre. Verify a same-level side contact and use a vertical pick
        # at the measured centre. Never bypass the live unintended contact guard.
        for k in self.obstacles.values():
            xyz = self.read()
            src, dst = xyz[k], goal[k]
            side = int(src[1] > 0)
            if (
                abs(src[2] - xyz["B"][2]) > 0.002
                or np.max(abs(src[:2] - xyz["B"][:2])) < EDGE - 0.002
                or not reachable(src, side, 0.35)
                or not reachable(dst, side, 0.35)
                or any(
                    np.max(abs(v[:2] - dst[:2])) < EDGE + 0.003
                    for key, v in xyz.items()
                    if key != k
                )
            ):
                raise Rejected("blocked_escape")
            self.run_pair([Leg(k, side, src, dst, dst, 0.35)], xyz)
            self.stow()

    def inspect_disturbance(self, before):
        """Observe motion after a push without reading free-body velocities or contact IDs."""
        last = None
        for _ in range(8):
            frames = camera.capture(self)
            try:
                center, yaw = blue_square(frames)
                face = socket_direction(frames)
                current = np.r_[center, HALF * yaw, HALF * face]
            except Rejected:
                last = None
            else:
                if last is not None and np.linalg.norm(current - last) < 0.001:
                    break
                last = current
            for _ in range(4):
                self.tick()
        else:
            raise Rejected("socket_not_stable")

        # Locate other objects independently. A yawed blue block can exceed
        # the axis-aligned extent limit until it is squared up.
        groups = camera._point_groups(frames)
        for k, original in before.items():
            if k == "B":
                continue
            pts = groups.get(tuple(PALETTE).index(k))
            if pts is None or len(pts) < 60:
                raise Rejected("missing_detection")
            x, y, _ = pts.T
            try:
                xy = np.array([camera._center(x, y), camera._center(y, x)])
            except ValueError as exc:
                raise Rejected("obstacle_occluded") from exc
            delta = np.linalg.norm(xy - original[:2])
            if delta > 0.005:
                self.obstacles[k] = k
                self.event("observed_displacement", key=k, mm=float(delta * 1000))

    def push(self, height):
        before = self.read() if socket_recovery() else None
        self.obstacles.clear()
        self.blue_face = -2
        self.event("push", height_mm=height * 1000.0)
        try:
            probe = disturb(self, height)
        finally:
            self.data.xfrc_applied[self.bids["B"]] = 0
        if before is not None:
            self.inspect_disturbance(before)
        probe["obstacles"] = list(self.obstacles.values())
        self.event("push_end", shift_mm=probe["shift_mm"])
        return probe


def recover(
    case,
    seed=0,
    centre=False,
    observe=None,
    goal=None,
    record=True,
    blocked=None,
    hook=None,
):
    """Run a complete measured recovery. Set blocked to control disturbance order.

    With blocked=True, place blue first so orange still occupies the push path.
    With blocked=False, clear that path before the push. With None, use camera
    distances to pick the order. The environment applies the initial push and
    one identical re-test after a blockage. No other external force is applied.
    """
    if case.code != "08":
        raise ValueError("recovery expert is for task 08")
    goal = camera.target(case) if goal is None else goal
    rig = RecoveryRig(case, seed, record, observe)
    rig.controller = hook
    history = []
    probes = []
    reason = "success"
    height = 0.040 if centre else 0.010
    try:
        first = rig.read(inspect=True)
        if set(goal) != set(first) or rig.blue_face != 1:
            raise Rejected("invalid_start")
        if blocked is None:
            action, _ = plan(first, goal)
            blocked = bool(action and action[0] == "B")
        if not blocked:
            rig.place(goal, set(goal) - {"B"})
        rig.place(goal, ["B"])
        probes.append(rig.push(height))
        rig.correcting = True
        xyz = rig.after_push()
        if rig.obstacles:
            rig.event("clear", keys=list(rig.obstacles.values()))
            rig.clear(goal)
            xyz = rig.read(inspect=True)
            rig.right_blue(xyz)
            rig.place(goal, ["B"])
            rig.event("cleared")
            rig.correcting = False
            probes.append(rig.push(height))
            rig.correcting = True
            xyz = rig.after_push()
        if rig.obstacles:
            raise Rejected("uncleared_obstacle")
        rig.right_blue(xyz)
        rig.place(goal, ["B"])
        rig.read(inspect=True)
        if rig.blue_face != 1 or not any(
            x["key"] == "B" and x["time"] > probes[-1]["end"] for x in rig.moves
        ):
            raise Rejected("recovery_not_tested")
        rig.event("recovered")
        rig.correcting = False
        solve(rig, lambda sim: sim.read(), goal)
        rig.mode = "verify"
        for i in range(HOLD + 1):
            if i:
                rig.tick()
            if rig.attached() or rig.held is not None:
                raise Rejected("still_attached")
            if min(rig.data.xpos[rig.heads, 2]) < 0.34:
                raise Rejected("hands_not_clear")
            history.append(physical(rig)["matched"])
        if probes[-1]["shift_mm"] <= 150:
            raise Rejected("insufficient_disturbance")
        if min(history) != len(case.goal):
            raise Rejected("not_stable")
    except Rejected as exc:
        reason = str(exc)
    rig.expert = {k: np.asarray(v) for k, v in rig.expert.items()}
    return rig, {
        "code": case.code,
        "seed": seed,
        "scored": True,
        "success": reason == "success",
        "reason": reason,
        "centre": bool(centre),
        "blocked": bool(blocked),
        "hand": rig.hand,
        "phase": rig.mode,
        "collision": rig.fault,
        "time_s": float(rig.data.time),
        "state": physical(rig),
        "needed": len(case.goal),
        "moves": rig.moves,
        "rounds": rig.rounds,
        "presses": [],
        "keys": [],
        "paths": [],
        "events": rig.events,
        "disturbance": probes[-1] if probes else None,
        "disturbances": probes,
        "history": history,
        "start": {k: v.tolist() for k, v in rig.initial.items()},
        "goal_xyz": {k: v.tolist() for k, v in goal.items()},
        "object_order": list(rig.bids),
        "parallel_ticks": rig.parallel_ticks,
        "dual_hold_ticks": rig.dual_hold_ticks,
        "handoffs": rig.handoffs,
        "bits0": [],
        "free_15s": [],
        "check_3000": rig.budget,
        "detached": not bool(rig.attached()),
    }


def replay_expert(case, seed, expert):
    """Reintegrate the arm commands and external test wrench without injecting poses.

    Bench initialization reproduces the recorded six settling ticks. From that
    point the observed poses/velocities are checks only, never simulator inputs.
    """
    rig = MotionBench(case, seed)
    d, m = rig.data, rig.model
    n = len(expert["seconds"])
    start = round(d.time / 0.040)
    if (
        n <= start
        or any(len(v) != n for v in expert.values())
        or not np.allclose(expert["seconds"], np.arange(n) * 0.040, atol=1e-8, rtol=0)
        or np.any(expert["phase"][:start] != "reset")
    ):
        raise ValueError("invalid demonstration clock")
    names = {value: key for key, value in rig.bids.items()}
    for i in range(start, n):
        if not all(
            np.allclose(snapshot, expert[k][i], atol=1e-8, rtol=0)
            for k, snapshot in (
                ("qpos", d.qpos),
                ("qvel", d.qvel),
                ("previous_ctrl", d.ctrl),
            )
        ):
            raise ValueError(f"inconsistent state at tick {i}")
        active = expert["active"][i].astype(bool)
        if not active[rig.hand_ids].all():
            raise ValueError("gripper linkage was disabled")
        for idx in np.flatnonzero(d.eq_active & ~active):
            del rig.loads[rig.heads.index(m.eq_obj1id[idx])]
            d.eq_active[idx] = False
        for idx in np.flatnonzero(active & ~d.eq_active.astype(bool)):
            rig._latch(
                SimpleNamespace(
                    hand=rig.heads.index(m.eq_obj1id[idx]), key=names[m.eq_obj2id[idx]]
                )
            )
        force = expert["wrench"][i]
        if np.any(force) and expert["phase"][i] != "poke":
            raise ValueError("unexpected external wrench")
        d.xfrc_applied[rig.bids["B"]] = force
        prev = d.ctrl.copy()
        delta = (expert["ctrl"][i] - prev) / rig.substeps
        for step in range(1, rig.substeps + 1):
            d.ctrl[:] = prev + step * delta
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
    if rig.attached() or np.max(np.abs(d.xfrc_applied)) > 0:
        raise ValueError("demonstration still under constraint or disturbance")
    return physical(rig)
