"""Single ground robot. Adapt the project's pole-mounted A0912 pair to a V shoulder frame."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from Benchmark.rigs.robot import SEEDS, tree

from .carrier import duplicate
from .control import DOWN
from .cube_rebuild import PERIOD, Rejected, add, quat
from .earth_dual import PREFIX, SIGNS, TURN
from .scene import ROBOT_XML, VIS, vec
from .transfer_rig import REST, motion_shapes
from .transfer_rig import Bench as Tabletop
from .transfer_rig import make_bench as task_objects

# Reference screenshot has no scale. Keep the local mast, crossbar and robot link dimensions.
PITCH_DEG = 32.0
HUB = 0.085
DARK = ".095 .118 .16 1"
BAND = ".08 .23 .58 1"
WHITE = ".92 .94 .955 1"
METAL = ".68 .72 .76 1"
SPEED = np.array([0.042, 0.042, 0.026, 0.015, 0.015, 0.016])


_shapes = ContextVar("assembly_shapes", default=None)


@contextmanager
def using_curves(curves):
    """Override the legacy checkpoint for this simulation context only."""
    token = _shapes.set(curves)
    try:
        yield
    finally:
        _shapes.reset(token)


@lru_cache
def _column():
    # Obtain the local instrumented pole itself. No mobile base, free satellite or extra arms.
    base = tree("pick_place", "dual").find("worldbody/body[@name='rig']")
    base.attrib.pop("mocap")
    for mount in list(base.findall("body")):
        base.remove(mount)
    for g in base.findall("geom"):
        if g.get("name") in ("crossbar", "mast"):
            g.set("rgba", DARK if g.get("name") == "crossbar" else ".20 .235 .29 1")
        elif g.get("size") == "0.097 0.012":
            g.set("rgba", ".14 .17 .22 1")
    return base


def make_bench(case):
    root = task_objects(case)
    root.set("model", "A0912_V_" + case.code)
    w = root.find("worldbody")
    base = deepcopy(_column())
    for color, value in (
        ("metal", WHITE),
        ("blue", ".83 .865 .91 1"),
        ("sky_blue", BAND),
    ):
        root.find(f"asset/material[@name='{color}']").set("rgba", value)
    w.insert(0, base)
    add(
        base,
        "geom",
        name="mast_collar",
        type="cylinder",
        pos=".035 0 .73",
        size=".106 .128",
        rgba=".084 .102 .128 1",
        **VIS,
    )
    add(
        base,
        "geom",
        type="cylinder",
        pos=".035 0 .843",
        size=".107 .004",
        rgba=BAND,
        **VIS,
    )
    add(
        base,
        "geom",
        type="cylinder",
        pos=".035 0 .084",
        size=".086 .046",
        rgba=DARK,
        **VIS,
    )
    for side, pre in enumerate(PREFIX):
        sign = SIGNS[side]
        angle = -sign * np.deg2rad(90 - PITCH_DEG)
        axis = Rotation.from_euler("x", angle).as_matrix()[:, 2]
        joint = np.array([0.035, sign * 0.146, 0.735])
        mount = w.find(f"body[@name='{pre}mount']")
        w.remove(mount)
        for g in list(mount.findall("geom")):
            if not g.get("mesh"):
                mount.remove(g)
        mount.set("pos", vec(joint + HUB * axis))
        mount.set("euler", vec([angle, 0.0, 0.0]))
        base.append(mount)
        for off, r, h, c in (
            (0, 0.093, 0.058, DARK),
            (0.060, 0.094, 0.009, METAL),
            (0.073, 0.094, 0.005, BAND),
            (0.081, 0.092, 0.004, WHITE),
        ):
            add(
                base,
                "geom",
                type="cylinder",
                pos=vec(joint + axis * off),
                euler=vec([angle, 0.0, 0.0]),
                size=vec([r, h]),
                rgba=c,
                **VIS,
            )
        wrist = mount.find(".//body[@name='" + pre + "link_6']")
        wrist.remove(wrist.find(f"body[@name='{pre}head']"))
        # Tool coordinate only. All fingertip geometry and inertia live in the vendor mechanism.
        add(wrist, "body", name=pre + "head", pos=vec([0, 0, TIP_Z]))
        wrist.append(duplicate(_stock_hand()) if side else deepcopy(_stock_hand()))
        for s in (-1, 1):
            for z in (0.673, 0.799):
                add(
                    base,
                    "geom",
                    type="cylinder",
                    pos=vec([0.128, s * 0.045, z]),
                    size=".008 .007",
                    rgba=DARK,
                    euler="0 1.570796327 0",
                    **VIS,
                )
    if case.category == "pinch":
        root.find("equality").clear()
    install_hands(root)
    # One tabletop extending to the central foot, preserving the measured surface height.
    first = w.find("geom")
    first.attrib.update(pos=".46 0 -.035", size=".62 .69 .035")
    if case.code == "08" and socket_recovery():
        socket_surface(w.find("body[@name='cube_B']"))
    elif case.code == "08":
        blue = w.find("body[@name='cube_B']")
        for face, s, c in (("north", 1, "1 1 1 1"), ("south", -1, ".01 .01 .01 1")):
            add(
                blue,
                "geom",
                name=face + "_B",
                type="cylinder",
                pos=vec([0.0, 0.0, s * 0.0402]),
                size=".008 .0002",
                rgba=c,
                **VIS,
            )
    return root


def socket_recovery():
    """Use the socket workpiece only for the unified model's task suite."""
    return _shapes.get() is not None


def socket_surface(body):
    """Two square recesses in the rendered solid, with its original collision hull.

    The 40 mm openings are 12 mm deep on the insertion face and 5 mm
    deep on the base. No contrasting material or face overlay is used.
    """
    from .cube_rebuild import block

    hull = body.find("geom[@name='solid_B']")
    color = hull.get("rgba")
    hull.set("rgba", "0 0 0 0")
    block(body, [0, 0, -.0035], [.04, .04, .0315], color, **VIS)
    for sign, depth in ((1, .012), (-1, .005)):
        z = sign * (.04 - depth / 2)
        for offset in (-.03, .03):
            block(body, [offset, 0, z], [.01, .04, depth / 2], color, **VIS)
            block(body, [0, offset, z], [.02, .01, depth / 2], color, **VIS)


GRIP = 170.0
TIP_Z = 0.17294


@lru_cache
def _stock_hand():
    # Use the source already selected by the local dual-pole workstation, including its pad paint.
    hand = ET.parse(ROBOT_XML).find(".//body[@name='base_mount']")
    for body in hand.iter("body"):
        body.set("gravcomp", "1")
    for g in hand.findall(".//geom[@mesh='pad'][@class='visual']"):
        g.set("material", "orange_tip")
    return hand


def install_hands(xml):
    """Install both local 2F-85 transmissions after the task actuators and object welds."""
    src = ET.parse(ROBOT_XML)
    asset = xml.find("asset")
    asset.extend(src.findall("asset/mesh[@class='2f85']"))
    add(asset, "material", name="orange_tip", rgba=".97 .40 .055 1")
    for tag in ("contact", "tendon", "equality", "actuator"):
        dest = xml.find(tag)
        if dest is None:
            dest = add(xml, tag)
        row = list(src.find(tag))
        if tag == "actuator":
            row = [e for e in row if e.get("class") == "2f85"]
        dest.extend(row)
        dest.extend(duplicate(e) for e in row)


def init_hands(rig):
    m = rig.model
    rig.grippers = np.array([m.actuator(p + "fingers_actuator").id for p in PREFIX])
    rig.fingers = [
        tuple(
            {m.geom(f"{p}{finger}_pad{j}").id for j in (1, 2)}
            for finger in ("left", "right")
        )
        for p in PREFIX
    ]
    rig.pads = [l | r for l, r in rig.fingers]
    rig.hand_ids = np.flatnonzero(m.eq_type != mj.mjtEq.mjEQ_WELD)
    rig.hold_ids = np.flatnonzero(m.eq_type == mj.mjtEq.mjEQ_WELD)
    if len(rig.hand_ids) != 6 or m.ntendon != 2 or not m.eq_active0[rig.hand_ids].all():
        raise ValueError("incomplete 2F-85 transmission")


@lru_cache
def _settled(cmd):
    # Start the fingers at an independently settled posture. No joint is overwritten during motion.
    m = mj.MjModel.from_xml_path(str(ROBOT_XML))
    m.opt.gravity[:] = 0
    m.opt.timestep = 0.002
    d = mj.MjData(m)
    d.ctrl[m.actuator("fingers_actuator").id] = cmd
    mj.mj_step(m, d, nstep=750)
    return {m.joint(i).name: float(d.joint(i).qpos[0]) for i in range(6, m.njnt)}


def ready_hands(rig, cmd=GRIP):
    for pre in PREFIX:
        for name, q in _settled(cmd).items():
            rig.data.joint(pre + name).qpos[0] = q
    rig.data.ctrl[rig.grippers] = cmd


def arm_geoms(m):
    groups = np.full(m.ngeom, -1, int)
    for side, pre in enumerate(PREFIX):
        descendants = {m.body(pre + "mount").id}
        for i, parent in enumerate(m.body_parentid):
            if parent in descendants:
                descendants.add(i)
        groups[np.isin(m.geom_bodyid, list(descendants))] = side
    return groups


class Bench(Tabletop):
    def __init__(self, case, seed=0, record=False):
        self.case = case
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(make_bench(case), encoding="unicode")
        )
        self.data = mj.MjData(m)
        self.scratch = mj.MjData(m)
        self.drives = np.array(
            [[m.actuator(f"{p}joint_{j}").id for j in range(1, 7)] for p in PREFIX]
        )
        self.joints = np.array(
            [[m.joint(f"{p}joint_{j}").id for j in range(1, 7)] for p in PREFIX]
        )
        self.qids = m.jnt_qposadr[self.joints]
        self.dofs = m.jnt_dofadr[self.joints]
        self.heads = [m.body(p + "head").id for p in PREFIX]
        init_hands(self)
        ready_hands(self, 110.0 if case.category == "buttons" else GRIP)
        self.armgeom = arm_geoms(m)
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
        self.curve = _shapes.get() if _shapes.get() is not None else motion_shapes()
        self.park = np.array([[0.60, s * 0.394, REST] for s in SIGNS])
        self.desired = self.park.copy()
        self.controller = None
        self.reset_bench(seed)
        self.mode = "ready"

    def attached(self):
        return bool(self.data.eq_active[self.hold_ids].any())

    def bilateral(self, side, geom):
        touching = set()
        for contact in self.data.contact:
            if contact.dist <= 0 and geom in contact.geom:
                touching.update(contact.geom)
        return all(touching & pads for pads in self.fingers[side])

    def latch(self, key):
        m, d = self.model, self.data
        side = self.hand
        target = self.blocks[key]
        if (
            self.attached()
            or not self.bilateral(side, target)
            or not all(self.normal_load(ps, {target}) > 0 for ps in self.fingers[side])
        ):
            raise Rejected("missed_pick")
        idx = m.equality(PREFIX[side] + "hold_" + key).id
        x, r = self.pose(self.heads[side])
        y, s = self.pose(self.bids[key])
        m.eq_data[idx, 3:6] = r.T @ (y - x)
        m.eq_data[idx, 6:10] = quat(r.T @ s)
        d.eq_active[idx] = True
        self.held = key
        return idx, self.contacts_at(side, target)

    def solve(self, side, a, seed):
        if self.mode == "reset":
            seed = np.array(SEEDS[side])
            seed[-1] -= TURN[side]
        rot = Rotation.from_euler("z", TURN[side] + a[3]).as_matrix() @ DOWN
        return self.solve_rotation(side, a[:3], rot, seed)

    def solve_rotation(self, side, xyz, rot_matrix, seed):
        m, d = self.model, self.scratch
        bid = self.heads[side]
        q = seed.copy()
        jac = np.empty((6, m.nv))
        for _ in range(45):
            d.qpos[self.qids[side]] = q
            mj.mj_kinematics(m, d)
            r = d.xmat[bid].reshape(3, 3)
            err = np.r_[
                xyz - d.xpos[bid], Rotation.from_matrix(rot_matrix @ r.T).as_rotvec()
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
