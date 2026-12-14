"""Two opposed A0912s assemble the OreSat shell on a spring-supported bench."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .control import DOWN
from .cube_rebuild import (
    CENTER,
    CLEAR,
    HOLD,
    ORDER,
    PARTS,
    PERIOD,
    TOL_DEG,
    TOL_MM,
    CubeRig,
    Rejected,
    add,
    block,
    quat,
    scene,
)
from .scene import GRAVITIES, VIS, vec

TASK = "oresat_earth_dual"
PREFIX = ("", "arm2_")
SIGNS = (-1, 1)
TURN = (np.pi / 2, -np.pi / 2)
BASE = 0.79
RACK = 0.306
LUG = 0.170
LUG_Z = 0.192
FEED = 0.108
PLAY = 0.00072
RAISE = 0.00044
TABLE = 0.120
GOLD = ".94 .56 .12 1"
STEEL = ".49 .61 .69 1"
DARK = ".12 .20 .30 1"
TEAL = ".02 .72 .69 1"
COLORS = (TEAL, ".96 .37 .08 1")
RAD = np.pi / 180
OFFSETS = np.array([0.003, 0.003, 0.0003, 1.5 * RAD])


def rack(i):
    return np.array([0.6 + (i // 2 - 2) * 0.142, SIGNS[i % 2] * RACK, PARTS[i].rack[2]])


def guides(world):
    """A pair of physical U channels in each frame's own coordinates.

    Local frame y points toward the top cap. Local -z points outwards.
    The panel starts clear of the channels at +y and travels to a stop at -y.
    """
    for p in PARTS[6:]:
        b = world.find(f".//body[@name='{p.parent}']")
        for j in (-1, 1):
            edge = 0.0415 + PLAY
            opts = {"solref": ".004 1", "friction": ".25 .001 .0001", "mass": "0"}
            block(
                b,
                [j * (edge + 0.00085), 0, -0.00480],
                [0.00085, 0.046, 0.0018],
                GOLD,
                name=f"side_{p.name}_{j}",
                **opts,
            )
            block(
                b,
                [j * (edge - 0.00075), 0, -0.006175],
                [0.00245, 0.046, 0.000425],
                GOLD,
                name=f"lip_{p.name}_{j}",
                **opts,
            )
            block(
                b,
                [j * 0.029, -0.051, -0.00465],
                [0.006, 0.001, 0.00165],
                GOLD,
                name=f"stop_{p.name}_{j}",
                **opts,
            )


def make_scene():
    root = scene()
    root.set("model", TASK)
    root.find("option").set("gravity", vec(GRAVITIES["earth"]))
    world = root.find("worldbody")
    actuators = root.find("actuator")
    tree = world.find("body[@name='link_1']")
    foot = world.find("geom[@mesh='A0912_0_0']")
    world.remove(tree)
    world.remove(foot)
    drives = list(actuators)[:6]
    for a in drives:
        actuators.remove(a)
    for side, pre in enumerate(PREFIX):
        base = ET.Element(
            "body",
            name=pre + "mount",
            pos=vec([0.60, SIGNS[side] * BASE, 0]),
            euler=vec([0, 0, TURN[side]]),
        )
        arm = deepcopy(tree)
        base.append(deepcopy(foot))
        base.append(arm)
        for node in arm.iter():
            if node.tag == "body":
                node.set("gravcomp", "1")
            if node.get("name"):
                node.set("name", pre + node.get("name"))
            if node.get("rgba") == ".03 .72 .74 1":
                node.set("rgba", COLORS[side])
        for a in drives:
            motor = deepcopy(a)
            for key in ("name", "joint"):
                motor.set(key, pre + a.get(key))
            motor.set("kp", str(2 * float(a.get("kp"))))
            actuators.append(motor)
        block(base, [0, 0, -0.015], [0.118, 0.118, 0.015], DARK, **VIS)
        block(base, [0, 0, -0.008], [0.119, 0.119, 0.003], COLORS[side], **VIS)
        world.insert(side, base)
    # A passive vertical carriage supports the indexer. Its compression changes
    # the *actual* pose of the receiver. Either arm can push on the far lug.
    cradle = world.find("body[@name='cradle']")
    world.remove(cradle)
    slide = ET.Element("body", name="carriage", pos=vec(CENTER))
    world.insert(2, slide)
    add(
        slide,
        "joint",
        type="slide",
        name="spring",
        axis="0 0 1",
        damping="115",
        stiffness="4100",
        springref=".0058",
        range="0 .0065",
        solreflimit=".004 1",
        solimplimit=".999 .9999 .0001",
    )
    add(slide, "inertial", pos="0 0 -.08", mass=".35", diaginertia=".01 .01 .01")
    cradle.set("pos", "0 0 0")
    slide.append(cradle)
    for side, sign in enumerate(SIGNS):
        block(
            slide,
            [0, sign * LUG, LUG_Z - CENTER[2] - 0.006],
            [0.047, 0.047, 0.006],
            COLORS[side],
            name=f"support_{side}",
            solref=".005 1",
        )
        block(slide, [0, sign * LUG, -0.068], [0.026, 0.028, 0.031], STEEL, **VIS)
        block(slide, [0, sign * 0.113, -0.110], [0.031, 0.079, 0.011], DARK, **VIS)
    block(slide, [0, 0, -0.111], [0.104, 0.105, 0.011], DARK, **VIS)
    # Both arms share the fixed base. Transfer trays remain clamped until pickup.
    for g in list(world.findall("geom")):
        if g.get("type") == "cylinder":
            world.remove(g)
            continue
        if g.get("type") != "box":
            continue
        pos = np.fromstring(g.get("pos"), sep=" ")
        if np.isclose(pos[2], 0.07):
            g.set("size", ".44 .407 .015")
            g.attrib.update(contype="1", conaffinity="1", name="workbench")
            continue
        i = min(range(10), key=lambda i: np.linalg.norm(pos - PARTS[i].rack))
        g.set("pos", vec(pos + rack(i) - PARTS[i].rack))
    block(world, [0.6, 0, -0.052], [0.52, 1.0, 0.022], ".17 .235 .30 1", **VIS)
    block(world, [0.60, 0, 0.022], [0.366, 0.325, 0.047], DARK, **VIS)
    for i, p in enumerate(PARTS):
        world.find(f"body[@name='{p.name}']").set("pos", vec(rack(i)))
        eq = root.find(f"equality/weld[@name='tool_{p.name}']")
        eq.set("body1", PREFIX[i % 2] + "head")
    # The completed assembly is lowered onto a load-bearing receiving table.
    bed = add(world, "body", name="bed", pos=vec([0.60, 0, TABLE]))
    add(
        bed,
        "joint",
        name="jack",
        type="slide",
        axis="0 0 1",
        damping="380",
        range="-.001 .055",
    )
    add(bed, "inertial", pos="0 0 -.008", mass=".46", diaginertia=".001 .001 .002")
    add(actuators, "position", name="jack", joint="jack", kp="90000")
    block(
        bed,
        [0, 0, -0.005],
        [0.069, 0.069, 0.005],
        STEEL,
        name="landing",
        solref=".004 1",
        friction=".9 .002 .0001",
    )
    add(
        bed,
        "geom",
        type="cylinder",
        pos="0 0 -.024",
        size=".044 .018",
        rgba=DARK,
        **VIS,
    )
    for hinge in ("turn", "tilt"):
        actuators.find(f"position[@name='{hinge}']").set("kp", "1200")
        world.find(f".//joint[@name='{hinge}']").set("damping", "9")
    add(
        root.find("equality"),
        "weld",
        name="closing_frame_ny",
        body1="frame_px",
        body2="frame_ny",
        active="false",
    )
    for weld in root.findall("./equality/weld"):
        weld.attrib.update(solref=".004 1", solimp=".996 .999 .0002", torquescale=".22")
    guides(world)
    return root


def check_slide(trace, stop):
    points = np.asarray(trace)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 16
        or not np.isfinite(points).all()
    ):
        raise Rejected("guide_trace")
    x, y, h = points.T
    # Sampled in the mating frame, not in command coordinates.
    if (
        x[0] > -0.100
        or abs(x[-1]) > 0.0005
        or np.max(np.diff(x)) > 0.012
        or np.min(np.diff(x)) < -0.001
        or np.max(np.abs(y)) > PLAY
        or np.min(h) < -0.00045
        or np.max(h) > 0.00105
    ):
        raise Rejected("guide_path")
    if not stop:
        raise Rejected("missing_end_stop")


def resolve_path(q, p):
    """Recover the trajectory of a free PCB relative to its moving parent rail."""
    parent = PARTS[ORDER.index(p.parent)]
    q = np.asarray(q)
    r = Rotation.from_quat(np.roll(q[:, 0, 3:], -1, axis=1)).as_matrix()
    delta = np.einsum("tji,tj->ti", r, q[:, 1, :3] - q[:, 0, :3])
    pose = (delta @ parent.rot.T + parent.xyz - p.xyz) @ p.rot
    return np.stack([-pose[:, 1], pose[:, 0], pose[:, 2]], axis=1)


class GroundRig(CubeRig):
    name = TASK
    gravity = "earth"

    def __init__(self):
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(make_scene(), encoding="unicode")
        )
        self.data = mj.MjData(m)
        self.scratch = mj.MjData(m)
        self.drives = np.array(
            [[m.actuator(f"{pre}joint_{j}").id for j in range(1, 7)] for pre in PREFIX]
        )
        self.axes = np.array([m.actuator(k).id for k in ("tilt", "turn", "jack")])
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
        self.lugs = [m.geom(f"support_{j}").id for j in range(2)]
        self.foot = m.geom("landing").id
        self.socket = m.geom("socket_frame_px").id
        self.armgeom = np.full(m.ngeom, -1, int)
        for i, pre in enumerate(PREFIX):
            root = m.body(pre + "mount").id
            self.armgeom[m.body_rootid[m.geom_bodyid] == root] = i
        if not all(
            self.armgeom[g] == i for i, pads in enumerate(self.pads) for g in pads
        ):
            raise ValueError("tool geometry not assigned")
        self.blocked = []
        for i, p in enumerate(PARTS):
            forbidden = self.armgeom[:, None] != self.armgeom[None, :]
            pads = list(self.pads[i % 2])
            geoms = np.flatnonzero(m.geom_bodyid == m.body(p.name).id)
            forbidden[np.ix_(pads, geoms)] = False
            other = 1 - i % 2
            forbidden[list(self.pads[other]), self.lugs[other]] = False
            self.blocked.append(forbidden & forbidden.T)
        self.ids = {
            (k, p.name): m.equality(k + "_" + p.name).id
            for k in ("rack", "tool", "mount")
            for p in PARTS
        }
        self.ids["closing", "frame_ny"] = m.equality("closing_frame_ny").id
        self.partq = np.array([m.jnt_qposadr[m.joint(p.name).id] for p in PARTS])[
            :, None
        ] + np.arange(7)
        self.substeps = round(PERIOD / m.opt.timestep)
        self.park = np.array([[0.6, s * 0.228, CLEAR, 0.0] for s in SIGNS])
        self.home = np.array(
            [
                self.solve(i, self.park[i], np.array([0, 0.35, 1.6, 0, 1.2, 0.0]))
                for i in range(2)
            ]
        )

    def solve(self, side, a, seed):
        m, d = self.model, self.scratch
        bid = self.heads[side]
        q = seed.copy()
        jac = np.empty((6, m.nv))
        rot = Rotation.from_euler("z", TURN[side] + a[3]).as_matrix() @ DOWN
        for _ in range(35):
            d.qpos[self.qids[side]] = q
            mj.mj_kinematics(m, d)
            r = d.xmat[bid].reshape(3, 3)
            err = np.r_[
                a[:3] - d.xpos[bid], Rotation.from_matrix(rot @ r.T).as_rotvec()
            ]
            if np.linalg.norm(err) < 1e-7:
                return q
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], bid)
            j = jac[:, self.dofs[side]]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), err)
            q += dq / max(1.0, np.max(abs(dq)) / 0.22)
            q = np.clip(q, *m.jnt_range[self.joints[side]].T)
        raise Rejected("ik")

    def reset(self, seed):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[self.qids] = d.ctrl[self.drives] = self.home
        m.geom_contype[self.socket] = m.geom_conaffinity[self.socket] = 2
        rng = np.random.default_rng(seed)
        self.offsets = rng.uniform(-1, 1, (10, 4)) * OFFSETS
        for i, p in enumerate(PARTS):
            delta = self.offsets[i]
            yaw = Rotation.from_euler("z", delta[3]).as_matrix()
            d.joint(p.name).qpos[:] = np.r_[rack(i) + delta[:3], quat(yaw @ p.flat)]
        mj.mj_forward(m, d)
        for p in PARTS:
            self.switch("rack", p, True)
        mj.mj_forward(m, d)
        self.released = False
        self.max_drift = []
        self.last = np.r_[self.park.ravel(), 0.0, 0.0, 0.0]
        self.log = []
        self.samples = []
        self.labels = []
        self.measured = []
        self.retention = []
        self.clearance = []
        self.loads = []
        self.dense_hold = []
        self.dense_slide = []
        self.channel_q = None
        self.record = False
        self.index = 0
        self.observed = {}
        self.slide = []
        self.support_samples = []
        self.tips = self.pads[0]

    @property
    def tcp(self):
        return self.data.xpos[self.heads[self.index % 2]].copy()

    def normal_load(self, geoms, others):
        value = 0.0
        wrench = np.zeros(6)
        for i, c in enumerate(self.data.contact):
            if (
                (c.geom1 in geoms and c.geom2 in others)
                or (c.geom2 in geoms and c.geom1 in others)
            ) and c.dist <= 0:
                mj.mj_contactForce(self.model, self.data, i, wrench)
                value += wrench[0]
        return float(value)

    def support(self):
        side = 1 - self.index % 2
        return self.normal_load(self.pads[side], {self.lugs[side]})

    def require_support(self):
        if self.support() < 1.0 or abs(self.data.joint("spring").qpos[0]) > 0.00008:
            raise Rejected("missing_brace")

    def check_contacts(self):
        d, m = self.data, self.model
        if not d.ncon:
            return
        x, y = d.contact.geom.T
        forbidden = self.blocked[self.index][x, y]
        if forbidden.any():
            j = int(np.argmax(forbidden))
            a, b = x[j], y[j]
            self.observed["collision"] = [m.body(m.geom_bodyid[g]).name for g in (a, b)]
            if min(self.armgeom[a], self.armgeom[b]) >= 0:
                raise Rejected("arm_collision")
            raise Rejected("unintended_contact")

    def step_pose(self, a):
        m, d = self.model, self.data
        if (
            a.shape != (11,)
            or not np.isfinite(a).all()
            or np.max(abs(a[8:10] - d.ctrl[self.axes[:2]])) > 0.23
            or not -0.001 <= a[-1] <= 0.055
        ):
            raise Rejected("invalid_command")
        old = d.ctrl.copy()
        for i in range(2):
            sl = slice(i * 4, i * 4 + 4)
            cmd = a[sl]
            if (
                np.any(cmd[:3] < [0.29, -0.35, 0.14])
                or np.any(cmd[:3] > [0.91, 0.35, 0.41])
                or abs(cmd[3]) > 0.12
            ):
                raise Rejected("workspace")
            if np.max(abs(cmd - self.last[sl])) > 1e-12:
                q = self.solve(i, cmd, d.ctrl[self.drives[i]])
                if np.max(abs(q - d.qpos[self.qids[i]])) > 0.35:
                    raise Rejected("joint_delta")
                d.ctrl[self.drives[i]] = q
        d.ctrl[self.axes] = a[8:]
        self.last = a.copy()
        tracking = self.phase in ("slide", "fit") and self.index >= 6
        end = d.ctrl.copy()
        for j in range(self.substeps):
            if self.phase == "slide":
                d.ctrl[:] = old + (end - old) * ((j + 1) / self.substeps)
            mj.mj_step(m, d)
            self.check_contacts()
            if tracking:
                self.dense_slide.append(d.qpos[self.channel_q])
            if self.phase == "verify":
                self.dense_hold.append(d.qpos[self.partq])
        mj.mj_forward(m, d)
        self.check_contacts()
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable simulation")
        force = self.support()
        if self.phase in ("lower", "slide", "fit"):
            self.support_samples.append(force)
            self.require_support()
        if self.phase in ("slide", "fit") and self.index >= 6:
            self.slide.append(self.slot_position(PARTS[self.index]))
        if self.record:
            self.samples.append(
                (
                    self.index,
                    self.phase,
                    float(d.time),
                    d.qpos.copy(),
                    d.ctrl.copy(),
                    d.eq_active.copy(),
                    force,
                )
            )

    def slot_position(self, p):
        x, r = self.pose(p.parent)
        parent = PARTS[ORDER.index(p.parent)]
        shift = (r @ parent.rot.T).T @ (self.pose(p.name)[0] - x) + parent.xyz - p.xyz
        u, v, h = p.rot.T @ shift
        return [-float(v), float(u), float(h)]

    def capture(self, p):
        self.observed["tips"] = self.contacts(p)
        self.require_support()
        super().capture(p)

    def mount(self, p):
        self.require_support()
        self.observed.update(
            brace_min_n=min(self.support_samples),
            brace_max_n=max(self.support_samples),
            brace_ticks=len(self.support_samples),
        )
        if self.index >= 6:
            stops = {self.model.geom(f"stop_{p.name}_{j}").id for j in SIGNS}
            part = set(
                np.flatnonzero(self.model.geom_bodyid == self.model.body(p.name).id)
            )
            force = self.normal_load(stops, part)
            self.observed.update(end_stop_n=force, slide_m=self.slide)
            check_slide(self.slide, force > 0.01)
            trace = resolve_path(self.dense_slide, p)
            check_slide(trace, force > 0.01)
            self.observed["physics_samples"] = len(trace)
            self.observed["lateral_max_mm"] = float(abs(trace[:, 1]).max() * 1000)
            self.observed["height_range_mm"] = (
                1000 * np.array([trace[:, 2].min(), trace[:, 2].max()])
            ).tolist()
            self.observed["travel_mm"] = 1000 * (self.slide[-1][0] - self.slide[0][0])
        if p.name == "frame_ny":
            err = self.relative_errors()[self.index]
            self.observed["loop_error"] = err.tolist()
            if not (err[0] <= TOL_MM and err[1] <= TOL_DEG):
                raise Rejected("frame_closure")
        super().mount(p)
        if p.name == "frame_ny":
            self.switch("closing", p, True)

    def expert(self, i, measurement):
        p = PARTS[i]
        hand = i % 2
        brace = 1 - hand
        poses = self.park.copy()
        pick = np.r_[rack(i), 0.0] + measurement
        pick[2] += p.thickness - 0.00018
        target = np.r_[p.target, 0.0]
        target[2] += p.thickness - 0.00013
        turns = p.angles.copy()
        turns[1] += 2 * np.pi * round((self.last[9] - turns[1]) / (2 * np.pi))
        poses[hand] = pick
        poses[hand, 2] = CLEAR
        poses[brace] = [0.6, SIGNS[brace] * LUG, CLEAR, 0]
        path = []
        prev = self.last.copy()

        def move(name, n, hold=0):
            nonlocal prev
            vec1 = np.r_[poses.ravel(), turns, 0.0]
            for k in range(1, n + 1):
                t = k / n
                u = t**3 * (10 + t * (-15 + 6 * t))
                path.append((name, prev + (vec1 - prev) * u))
            path.extend((name, vec1.copy()) for _ in range(hold))
            prev = vec1

        move("index", 34)
        poses[hand, 2] = pick[2] + 0.012
        poses[brace, 2] = LUG_Z + 0.012
        move("approach", 27)
        poses[hand, 2] = pick[2]
        poses[brace, 2] = LUG_Z - 0.001
        move("touch", 12, 9)
        poses[hand, 2] = CLEAR
        move("lift", 26)
        poses[hand] = target
        poses[hand, 2] = CLEAR
        if i >= 6:
            poses[hand, 0] -= FEED
        move("carry", 34)
        poses[hand, 2] = target[2] + 0.011
        move("lower", 22)
        if i >= 6:
            poses[hand, 2] = target[2] + 0.00013 + RAISE
            move("lower", 12, 6)
            poses[hand, 0] = target[0] - 0.0007
            move("slide", 60, 5)
            target[0] += 0.00021
        poses[hand] = target
        move("fit", 13, 10)
        poses[hand, 2] = CLEAR
        move("withdraw", 21)
        poses[brace, 2] = CLEAR
        move("unbrace", 23)
        poses[:] = self.park
        move("park", 15)
        return path

    def finish(self):
        final = np.r_[
            self.park.ravel(), 0.0, 2 * np.pi * round(self.last[9] / (2 * np.pi)), 0.0
        ]
        self.ramp("upright", final, 44, 14)
        height = self.data.joint("spring").qpos[0] + CENTER[2] - 0.05675 - TABLE
        final[-1] = height + 0.00023
        self.ramp("land", final, 26, 8)
        self.switch("mount", PARTS[0], False)
        self.model.geom_contype[self.socket] = self.model.geom_conaffinity[
            self.socket
        ] = 0
        self.released = True
        mj.mj_forward(self.model, self.data)
        self.phase = "verify"
        self.dense_hold.append(self.data.qpos[self.partq])
        parts = set(
            np.flatnonzero(
                np.isin(self.model.geom_bodyid, [self.model.body(k).id for k in ORDER])
            )
        )
        for j in range(HOLD + 1):
            if j:
                self.step_pose(self.last)
            self.clearance.append(
                min(
                    float(np.linalg.norm(self.data.xpos[head] - self.pose(k)[0]))
                    for head in self.heads
                    for k in ORDER
                )
            )
            self.retention.append(self.relative_errors().max(0).tolist())
            self.loads.append(self.normal_load({self.foot}, parts))

        q = np.asarray(self.dense_hold)
        ref = PARTS[0]
        orient = (
            Rotation.from_quat(np.roll(q[:, :, 3:].reshape(-1, 4), -1, axis=-1))
            .as_matrix()
            .reshape(len(q), 10, 3, 3)
        )
        axes = orient[:, 0] @ ref.rot.T
        delta = (
            q[:, :, :3]
            - q[:, :1, :3]
            - np.einsum("tij,kj->tki", axes, np.array([p.xyz - ref.xyz for p in PARTS]))
        )
        cosine = (
            np.sum(
                (axes[:, None] @ np.array([p.rot for p in PARTS])) * orient, axis=(2, 3)
            )
            - 1
        ) / 2
        self.max_drift = [
            float(1000 * np.max(np.linalg.norm(delta, axis=2))),
            float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max()),
        ]

    def ramp(self, name, dest, n, hold):
        self.phase = name
        src = self.last.copy()
        for t in np.arange(1, n + 1) / n:
            self.step_pose(src + (dest - src) * t**3 * (10 + t * (-15 + 6 * t)))
        for _ in range(hold):
            self.step_pose(dest)

    def complete(self):
        return bool(
            super().complete()
            and len(self.dense_hold) == 1 + HOLD * self.substeps
            and self.max_drift[0] <= TOL_MM
            and self.max_drift[1] <= TOL_DEG
            and self.active("closing", PARTS[3])
            and len(self.loads) == HOLD + 1
            and all(9.3 < v < 10.3 for v in self.loads[-6:])
            and all(
                r["arm"] == i % 2 and r["brace_min_n"] >= 1 and r["brace_ticks"] > 0
                for i, r in enumerate(self.log)
            )
            and all(
                r["travel_mm"] >= 100 and r["end_stop_n"] > 0.01 for r in self.log[6:]
            )
        )

    def run(self, seed=0, noise=0.0, policy=None, record=False, verbose=False):
        if noise < 0 or not np.isfinite(noise):
            raise ValueError("invalid noise")
        self.reset(seed)
        self.record = record
        rng = np.random.default_rng([seed, 872])
        try:
            for self.index, p in enumerate(PARTS):
                i = self.index
                self.tips = self.pads[i % 2]
                self.slide = []
                self.dense_slide = []
                if i >= 6:
                    self.channel_q = self.partq[[ORDER.index(p.parent), i]]
                self.support_samples = []
                self.observed = {"name": p.name, "arm": i % 2}
                xyz, r = self.pose(p.name)
                yaw = Rotation.from_matrix(r @ p.flat.T).as_rotvec()[2]
                measure = np.r_[xyz - rack(i), yaw] + noise * rng.normal(
                    size=4
                ) * np.array([0.001, 0.001, 0.0001, RAD])
                self.measured.append(measure)
                plan = self.expert(i, measure) if policy is None else policy(i, measure)
                last_phase = ""
                for phase, a in plan:
                    if phase == "lift" and last_phase == "touch":
                        self.capture(p)
                    if phase == "withdraw" and last_phase == "fit":
                        self.mount(p)
                    self.phase = phase
                    self.step_pose(a)
                    self.labels.append((i, phase, a))
                    last_phase = phase
                if not self.active("mount", p) or self.active("tool", p):
                    raise Rejected("incomplete_cycle")
                self.log.append(dict(self.observed, end_s=float(self.data.time)))
                if verbose:
                    print(
                        i,
                        {
                            k: round(v, 4) if isinstance(v, float) else v
                            for k, v in self.log[-1].items()
                            if k != "slide_m"
                        },
                        flush=True,
                    )
            self.finish()
            reason = "success" if self.complete() else "retention"
        except Rejected as e:
            reason = str(e)
        return {
            "task": TASK,
            "policy": "bc" if policy else "expert",
            "seed": seed,
            "noise": noise,
            "success": reason == "success",
            "reason": reason,
            "parts": self.log,
            "attempt": self.observed,
            "time_s": float(self.data.time),
            "retention": self.retention,
            "loads_n": self.loads,
            "max_hold_mm_deg": self.max_drift,
            "hold_samples": len(self.dense_hold),
            "clearance_m": self.clearance,
        }
