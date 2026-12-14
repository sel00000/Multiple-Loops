"""MuJoCo transfer bench. Keep the two A0912 mechanisms and the learned timing."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .cube_rebuild import PERIOD, Rejected, add, block, quat
from .earth_dual import PREFIX, SIGNS, GroundRig, make_scene
from .earth_learning import DualClone
from .scene import ROOT, VIS, vec
from .transfer_cases import DECK, EDGE, PALETTE, neighbors, world

CHECKPOINT = ROOT / "results/earth_dual/dual.npz"
POST = 0.143
TRAVEL = 0.004
LIT = (".94 .14 .22 1", ".10 .55 .99 1")
REST = 0.386
PITCH = 0.094


def button(k):
    i, j = divmod(k, 6)
    return np.array([0.60 + (i - 1.5) * PITCH, (j - 2.5) * PITCH, POST])


def rgba(key):
    return vec([*(int(PALETTE[key][i : i + 2], 16) / 255 for i in (0, 2, 4)), 1])


def make_bench(case):
    """Same actuated arms, bases, pads, damping and gravity. Replace fixture and workpieces."""
    root = make_scene()
    root.set("model", "transfer_" + case.code)
    w = root.find("worldbody")
    for obj in list(w):
        if obj.tag != "light" and obj.get("name") not in ("mount", "arm2_mount"):
            w.remove(obj)
    eq = root.find("equality")
    eq.clear()
    motors = root.find("actuator")
    for a in list(motors):
        if a.get("name") in {"tilt", "turn", "jack"}:
            motors.remove(a)
    assets = root.find("asset")
    for a in list(assets):
        if a.get("file", "").startswith("oresat_1u/"):
            assets.remove(a)
    block(w, [0.60, 0, -0.055], [0.495, 1.0, 0.025], ".105 .157 .248 1", **VIS)
    block(w, [0.6, 0, 0.026], [0.393, 0.524, 0.055], ".27 .34 .44 1", **VIS)
    block(
        w,
        [0.6, 0, DECK - 0.012],
        [0.397, 0.52, 0.012],
        ".16 .235 .315 1",
        name="surface",
        friction=".83 .001 .0001",
        solref=".006 1",
    )
    block(w, [0.6, 0, DECK + 0.00005], [0.396, 0.0012, 0.00005], ".52 .68 .78 1", **VIS)
    for sign in SIGNS:
        block(
            w,
            [0.6, 0.515 * sign, DECK + 0.0001],
            [0.396, 0.004, 0.0001],
            ".05 .69 .68 1" if sign < 0 else ".96 .4 .11 1",
            **VIS,
        )
    if case.category == "buttons":
        for k, b in enumerate(case.start["bits"]):
            pt = button(k)
            block(w, pt - [0, 0, 0.046], [0.046, 0.046, 0.011], ".73 .79 .83 1", **VIS)
            add(
                w,
                "geom",
                type="cylinder",
                pos=vec(pt - [0, 0, 0.023]),
                size=".007 .015",
                rgba=".09 .14 .18 1",
                **VIS,
            )
            slider = add(w, "body", name=f"key{k}", pos=vec(pt))
            add(
                slider,
                "joint",
                name=f"press{k}",
                type="slide",
                axis="0 0 -1",
                range="0 .009",
                damping="4",
                stiffness="520",
                springref="-.0006",
            )
            add(
                slider,
                "geom",
                type="cylinder",
                size=".016 .005",
                pos="0 0 -.005",
                rgba=LIT[b],
                name=f"cap{k}",
                mass=".016",
                solref=".005 1",
            )
    else:
        for name, slot in case.start.items():
            b = add(w, "body", name="cube_" + name, pos=vec(world(slot)))
            add(b, "freejoint", name="free_" + name)
            block(
                b,
                [0, 0, 0],
                [EDGE / 2] * 3,
                rgba(name),
                mass=".112",
                name="solid_" + name,
                solref=".006 1",
                friction=".83 .002 .0002",
                condim="4",
            )
            # The only allowable latch connects a contacted part to a moving tool.
            for pre in PREFIX:
                add(
                    eq,
                    "weld",
                    name=pre + "hold_" + name,
                    body1=pre + "head",
                    body2="cube_" + name,
                    active="false",
                    solref=".004 1",
                    solimp=".996 .999 .0002",
                    torquescale=".22",
                )
    return root


@lru_cache
def motion_shapes():
    """Project each learned phase onto its own displacement from the preceding endpoint."""
    bc = DualClone.load(CHECKPOINT)
    curves = {}
    for side in range(2):
        prev = np.array([0.60, SIGNS[side] * 0.228, 0.385])
        for key in dict.fromkeys(bc.phases[bc.ids == side]):
            a = np.array(
                [
                    cmd[4 * side : 4 * side + 3]
                    for phase, cmd in bc(side, np.zeros(4))
                    if phase == key
                ]
            )
            delta = a[-1] - prev
            if delta @ delta > 1e-10:
                u = (a - prev) @ delta / (delta @ delta)
                if abs(u[-1] - 1) > 1e-9 or np.min(np.diff(u)) < -1e-7:
                    raise ValueError("unexpected primitive")
                curves[side, key] = np.r_[0.0, u]
            prev = a[-1]
    return curves


class Bench(GroundRig):
    def __init__(self, case, seed=0, record=False):
        self.case = case
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(make_bench(case), encoding="unicode")
        )
        self.data = mj.MjData(m)
        self.scratch = mj.MjData(m)
        self.drives = np.array(
            [[m.actuator(f"{pre}joint_{j}").id for j in range(1, 7)] for pre in PREFIX]
        )
        self.joints = np.array(
            [[m.joint(f"{pre}joint_{j}").id for j in range(1, 7)] for pre in PREFIX]
        )
        self.qids = m.jnt_qposadr[self.joints]
        self.dofs = m.jnt_dofadr[self.joints]
        self.heads = [m.body(pre + "head").id for pre in PREFIX]
        self.pads = [
            {m.geom(f"{pre}tip_{i}_{j}").id for i in SIGNS for j in SIGNS}
            for pre in PREFIX
        ]
        self.armgeom = np.full(m.ngeom, -1, int)
        for i, pre in enumerate(PREFIX):
            self.armgeom[m.body_rootid[m.geom_bodyid] == m.body(pre + "mount").id] = i
        self.surface = m.geom("surface").id
        self.substeps = round(PERIOD / m.opt.timestep)
        self.puzzle = case.category == "buttons"
        self.bits = np.array(case.start.get("bits", []), dtype=np.uint8)
        self.keys = [m.geom(f"cap{k}").id for k in range(24)] if self.puzzle else []
        self.active_keys = set()
        self.presses = []
        self.blocks = (
            {} if self.puzzle else {k: m.geom("solid_" + k).id for k in case.start}
        )
        self.names = {v: k for k, v in self.blocks.items()}
        self.bids = {k: int(m.geom_bodyid[g]) for k, g in self.blocks.items()}
        self.record = record
        self.samples = []
        self.moves = []
        self.fault = None
        self.hand = -1
        self.target = None
        self.held = None
        self.mode = "reset"
        self.curve = motion_shapes()
        self.park = np.array([[0.60, s * 0.394, REST] for s in SIGNS])
        self.desired = self.park.copy()
        self.controller = None
        self.reset_bench(seed)

    def reset_bench(self, seed):
        m, d = self.model, self.data
        rng = np.random.default_rng(seed)
        # An unseen layout shifts an entire original pile together. Free bodies
        # have no rack constraints, even during initial settling.
        shifts = {}
        if not self.puzzle and seed:
            for name, slot in self.case.start.items():
                if slot[:2] not in shifts:
                    shifts[slot[:2]] = rng.uniform(-0.002, 0.002, 2)
                d.joint("free_" + name).qpos[:2] += shifts[slot[:2]]
        for side in range(2):
            q = self.solve(
                side, np.r_[self.park[side], 0], np.array([0, 0.35, 1.6, 0, 1.2, 0.0])
            )
            d.qpos[self.qids[side]] = d.ctrl[self.drives[side]] = q
        mj.mj_forward(m, d)
        for _ in range(6):
            self.tick()
        self.initial = self.positions()

    def positions(self):
        return {k: self.data.xpos[i].copy() for k, i in self.bids.items()}

    def contacts_at(self, side, geom):
        pads = set()
        for c in self.data.contact:
            if c.dist > 0:
                continue
            a, b = c.geom
            if a == geom and b in self.pads[side]:
                pads.add(b)
            if b == geom and a in self.pads[side]:
                pads.add(a)
        return len(pads)

    def crossings(self):
        d = self.data
        if not d.ncon:
            return
        x, y = d.contact.geom.T
        ax, ay = self.armgeom[x], self.armgeom[y]
        for j in np.flatnonzero(ax != ay):
            a, b = x[j], y[j]
            if ax[j] >= 0 and ay[j] >= 0:
                raise Rejected("arm_collision")
            if ax[j] < 0:
                a, b = b, a
            if self.mode == "probe":
                continue
            if self.hand < 0 or a not in self.pads[self.hand] or b != self.target:
                self.fault = [self.model.geom(int(g)).name for g in (a, b)]
                raise Rejected("unintended_contact")

    def switches(self):
        d = self.data
        for idx in np.flatnonzero(d.qpos[-24:] >= TRAVEL):
            k = int(idx)
            if k in self.active_keys:
                continue
            if (
                self.hand < 0
                or self.target != self.keys[k]
                or not self.contacts_at(self.hand, self.keys[k])
            ):
                raise Rejected("uncommanded_switch")
            force = self.normal_load(self.pads[self.hand], {self.keys[k]})
            if force <= 0:
                raise Rejected("switch_force")
            self.active_keys.add(k)
            self.bits[neighbors(k)] ^= 1
            self.presses.append(
                {
                    "key": k,
                    "hand": self.hand,
                    "time": float(d.time),
                    "force_n": force,
                    "depth_mm": float(d.qpos[-24 + k] * 1000),
                    "bits": self.bits.tolist(),
                }
            )
            for i in neighbors(k):
                self.model.geom_rgba[self.keys[i]] = np.fromstring(
                    LIT[self.bits[i]], sep=" "
                )
        self.active_keys = {k for k in self.active_keys if d.qpos[-24 + k] > 0.001}

    def tick(self, cmd=None, qref=None):
        m, d = self.model, self.data
        if cmd is not None:
            start = d.ctrl.copy()
            goal = start.copy()
            for side, point in cmd.items():
                q = (
                    self.solve(side, np.r_[point, 0.0], d.ctrl[self.drives[side]])
                    if qref is None
                    else qref
                )
                if np.max(abs(q - d.qpos[self.qids[side]])) > 0.35:
                    raise Rejected("joint_delta")
                goal[self.drives[side]] = q
                self.desired[side] = point
            delta = (goal - start) / self.substeps
        for j in range(self.substeps):
            if cmd is not None:
                d.ctrl[:] = start + (j + 1) * delta
            mj.mj_step(m, d)
            self.crossings()
            if self.puzzle and self.mode != "probe":
                self.switches()
        mj.mj_forward(m, d)
        self.crossings()
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("integration")
        if self.record:
            self.samples.append(
                (
                    float(d.time),
                    d.qpos.copy(),
                    self.bits.copy(),
                    self.mode,
                    self.hand,
                    self.target if self.target is not None else -1,
                    self.held or "",
                )
            )
        if self.controller is not None:
            self.controller(self)

    def move(self, phase, goal, ticks, wait=0):
        self.mode = phase
        src = self.desired[self.hand].copy()
        u = self.curve[self.hand, phase]
        n = max(ticks, int(np.ceil(np.linalg.norm(goal - src) / 0.022)))
        for x in np.interp(np.linspace(0, len(u) - 1, n + 1)[1:], np.arange(len(u)), u):
            point = src + (goal - src) * x
            old = self.data.ctrl[self.drives[self.hand]].copy()
            q = self.solve(self.hand, np.r_[point, 0.0], old)
            # Joint speed is bounded using the actual actuator limits and
            # damping, including at high-curvature segments of the IK path.
            count = max(
                1,
                int(
                    np.ceil(
                        np.max(
                            abs(q - old)
                            / np.array([0.042, 0.042, 0.026, 0.015, 0.015, 0.016])
                        )
                    )
                ),
            )
            if count > 20:
                raise Rejected("singular_step")
            for j in range(1, count + 1):
                self.tick({self.hand: point}, old + (q - old) * (j / count))
        for _ in range(wait):
            self.tick()

    def latch(self, key):
        m, d = self.model, self.data
        idx = m.equality(PREFIX[self.hand] + "hold_" + key).id
        count = self.contacts_at(self.hand, self.blocks[key])
        if d.eq_active.any() or count < 3:
            raise Rejected("missed_pick")
        x, r = self.pose(self.heads[self.hand])
        y, s = self.pose(self.bids[key])
        m.eq_data[idx, 3:6] = r.T @ (y - x)
        m.eq_data[idx, 6:10] = quat(r.T @ s)
        d.eq_active[idx] = True
        self.held = key
        return idx, count

    def transport(self, key, goal, hand, height=REST):
        _m, d = self.model, self.data
        start = d.xpos[self.bids[key]].copy()
        self.hand = hand
        self.target = self.blocks[key]
        pick = start + [0, 0, EDGE / 2 - 0.00038]
        self.move("index", np.r_[pick[:2], height], 14, 2)
        self.move("approach", pick + [0, 0, 0.013], 15)
        self.move("touch", pick, 12, 3)
        idx, tips = self.latch(key)
        self.move("lift", np.r_[pick[:2], height], 16, 5)
        dz = d.xpos[self.bids[key], 2] - start[2]
        if dz < 0.040:
            raise Rejected("not_lifted")
        offset = d.xpos[self.heads[hand]] - d.xpos[self.bids[key]]
        dst = goal + offset + [0.0, 0.0, 0.001]
        self.move("carry", np.r_[dst[:2], height], 17, 5)
        near = any(
            other != key
            and abs(pt[2] - goal[2]) < 0.03
            and np.max(abs(pt[:2] - goal[:2])) < 0.102
            for other, pt in self.positions().items()
        )
        self.move("lower", dst + [0, 0, 0.014], 64 if near else 15, 4)
        self.move("fit", dst, 13, 2)
        released = d.xpos[self.bids[key]].copy()
        if np.linalg.norm(released - goal) > 0.006:
            raise Rejected("missed_drop")
        d.eq_active[idx] = False
        self.held = None
        self.move("withdraw", np.r_[dst[:2], height], 18, 1)
        self.moves.append(
            {
                "key": key,
                "hand": hand,
                "tips": tips,
                "lift_mm": float(dz * 1000),
                "src": start.tolist(),
                "dst": goal.tolist(),
                "release": released.tolist(),
                "settled": d.xpos[self.bids[key]].tolist(),
                "time": float(d.time),
            }
        )
        self.target = None

    def park_hand(self, hand):
        self.hand = hand
        self.target = None
        self.move("park", self.park[hand], 15, 2)
        self.hand = -1

    def press(self, k):
        self.hand = int(k % 6 >= 3)
        self.target = self.keys[k]
        # Choose the pad on the centre-line side. The other three clear the
        # heads of neighbouring switches throughout the press.
        pos = button(k) + np.array([0.0335, SIGNS[self.hand] * 0.0335, 0])
        count = len(self.presses)
        self.move("index", pos + [0, 0, 0.050], 11, 2)
        self.move("approach", pos + [0, 0, 0.009], 6)
        self.move("touch", pos - [0, 0, 0.0065], 10, 2)
        self.move("withdraw", pos + [0, 0, 0.050], 8, 1)
        if (
            len(self.presses) != count + 1
            or self.presses[-1]["key"] != k
            or self.active_keys
        ):
            raise Rejected("press_cycle")
        self.target = None
