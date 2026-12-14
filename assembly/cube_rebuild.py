"""OreSat 1U shell reconstruction with ten independent free bodies.

The source CAD defines the reference transforms. Only reset writes free-joint
coordinates. Clutches and fasteners retain the relative transform at capture.
"""

from dataclasses import dataclass
from xml.etree import ElementTree as ET
from copy import deepcopy

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .control import Arm, DOWN
from .scene import ROBOT_XML, ROOT, VIS, vec

TASK = "oresat_rebuild"
ORIGINAL = ROOT / "models/oresat_1u/satellite.xml"
CENTER = np.array([0.60, 0.0, 0.218])
Z_RACK = 0.153
CLEAR = 0.385
PERIOD = 0.04
TOL_MM = 0.50
TOL_DEG = 0.50
HOLD = 25
ORDER = (
    "frame_px",
    "frame_py",
    "frame_nx",
    "frame_ny",
    "bottom",
    "top",
    "panel_px",
    "panel_py",
    "panel_nx",
    "panel_ny",
)
PARENTS = (
    "indexer",
    "frame_px",
    "frame_py",
    "frame_nx",
    "frame_px",
    "frame_px",
    "frame_px",
    "frame_py",
    "frame_nx",
    "frame_ny",
)
add = ET.SubElement


def orientation(beta, gamma):
    return Rotation.from_euler("YZ", [beta, gamma]).as_matrix()


def quat(r):
    return np.roll(Rotation.from_matrix(r).as_quat(), 1)


def error(p, r, q, s):
    return float(1e3 * np.linalg.norm(p - q)), float(
        np.rad2deg(np.arccos(np.clip((np.trace(r.T @ s) - 1) * 0.5, -1, 1)))
    )


@dataclass(frozen=True)
class Part:
    name: str
    parent: str
    xyz: np.ndarray
    rot: np.ndarray
    rack: np.ndarray
    thickness: float
    visual: tuple

    @property
    def angles(self):
        x, y, z = self.xyz
        if z:
            return np.array([0 if z > 0 else -np.pi, 0.0])
        return np.array([-np.pi / 2, -np.arctan2(y, x)])

    @property
    def flat(self):
        return orientation(*self.angles) @ self.rot

    @property
    def target(self):
        return CENTER + orientation(*self.angles) @ self.xyz


def parts():
    sat = ET.parse(ORIGINAL).find("./worldbody/body")
    elements = {b.get("name"): b for b in sat.findall("body")}
    for g in sat.findall("geom[@mesh]"):
        mesh = g.get("mesh")
        x, y, z = np.fromstring(g.get("pos"), sep=" ")
        k = mesh if z else "frame_" + ("p" if x + y > 0 else "n") + ("x" if x else "y")
        elements[k] = g
    if set(elements) != set(ORDER):
        raise ValueError("unexpected OreSat part list")
    for i, (name, parent) in enumerate(zip(ORDER, PARENTS, strict=True)):
        node = elements[name]
        xyz = np.fromstring(node.attrib["pos"], sep=" ")
        a, b = np.fromstring(node.attrib["xyaxes"], sep=" ").reshape(2, 3)
        rot = np.stack((a, b, np.cross(a, b)), axis=1)
        if node.tag == "body":
            geoms = list(node.findall("geom"))
            h = 0.001223
        else:
            g = deepcopy(node)
            for k in ("pos", "xyaxes"):
                del g.attrib[k]
            geoms = [g]
            h = 0.003 if name.startswith("frame") else 0.0008
        rack = np.array(
            [0.60 + (i % 5 - 2) * 0.142, (-1 if i < 5 else 1) * 0.215, Z_RACK]
        )
        yield Part(name, parent, xyz, rot, rack, h, tuple(geoms))


PARTS = tuple(parts())


def block(body, xyz, half, color, **kw):
    return add(body, "geom", type="box", pos=vec(xyz), size=vec(half), rgba=color, **kw)


def geometry(body, p):
    """Visible CAD and separate conservative, notched, contact shapes."""
    for g in p.visual:
        v = deepcopy(g)
        v.attrib.update(VIS)
        if v.get("rgba", "").endswith(" 0"):
            continue
        body.append(v)

    def shape(center, half):
        block(
            body,
            center,
            half,
            "0 0 0 0",
            group="3",
            solref=".006 1",
            friction=".7 .002 .0001",
        )

    if p.name.startswith("frame"):
        for sign in (-1, 1):
            shape([sign * 0.036, 0, 0.0024], [0.005, 0.0488, 0.0054])
            shape([0, sign * 0.043, 0.0024], [0.031, 0.0058, 0.0054])
            if p.name.endswith("x"):
                shape([sign * 0.04575, 0, 0.00425], [0.00425, 0.05675, 0.00425])
    elif p.name.startswith("panel"):
        shape([0, 0, 0], [0.0415, 0.05, 0.000823])
        for sign in (-1, 1):
            shape([0, sign * 0.029, 0.001023], [0.03475, 0.02, 0.0002])
    else:
        shape([0, 0, 0], [0.0395, 0.0395, 0.0008])


def add_datums(world):
    # Mating interface proxies, all expressed in the original body frame.
    # Each pair is isolated from other proxy pairs and normal CAD collisions.
    ref = {p.name: (p.xyz, p.rot) for p in PARTS}
    ref["indexer"] = (np.zeros(3), np.eye(3))
    for i, p in enumerate(PARTS):
        n = p.xyz / np.linalg.norm(p.xyz)
        if i == 0:
            seat = np.array([0.0422, 0, 0])
        elif i < 4:
            seat = 0.044 * n + 0.041 * PARTS[i - 1].xyz / 0.05
        elif i < 6:
            seat = n * 0.04975 + np.array([0.036, 0, 0])
        else:
            seat = 0.053 * n + 0.036 * p.rot[:, 0]
        bit = str(1 << (i + 1))
        for parent, sign, key in ((p.parent, -1, "socket"), (p.name, 1, "button")):
            x, r = ref[parent]
            b = world.find(f".//body[@name='{parent}']")
            add(
                b,
                "geom",
                name=key + "_" + p.name,
                type="sphere",
                size=".002",
                pos=vec(r.T @ (seat + sign * 0.002 * n - x)),
                rgba="0 0 0 0",
                group="3",
                contype=bit,
                conaffinity=bit,
                solref=".006 1",
                friction=".18 .001 .0001",
            )


def scene():
    root = ET.parse(ROBOT_XML).getroot()
    root.set("model", TASK)
    root.find("compiler").set("meshdir", str(ROOT / "models"))
    root.find("option").attrib.update(gravity="0 0 0", timestep=".002", iterations="50")
    asset = root.find("asset")
    for mesh in ET.parse(ORIGINAL).findall("./asset/mesh"):
        mesh.set("file", "oresat_1u/" + mesh.get("file"))
        asset.append(mesh)
    world = root.find("worldbody")
    for tag in ("contact", "tendon", "equality"):
        root.remove(root.find(tag))
    for g in asset.findall("mesh[@class='2f85']"):
        asset.remove(g)
    actuators = root.find("actuator")
    actuators.remove(actuators.find("general"))
    wrist = world.find(".//body[@name='link_6']")
    wrist.remove(wrist.find("body[@name='base_mount']"))
    for j, c in enumerate([260, 330, 220, 95, 90, 85], 1):
        world.find(f".//joint[@name='joint_{j}']").set("damping", str(c))
    metal = ".44 .55 .67 1"
    navy = ".074 .12 .18 1"
    gold = ".92 .50 .095 1"
    cyan = ".03 .72 .74 1"
    # Four-point mechanical transfer head in place of the stock parallel fingers.
    tool = add(wrist, "body", name="head", pos="0 0 .175")
    add(tool, "inertial", pos="0 0 -.09", mass=".58", diaginertia=".002 .002 .0006")
    add(tool, "site", name="pinch", size=".001", rgba="0 0 0 0")
    for z, r, h, c in [
        (-0.149, 0.033, 0.023, navy),
        (-0.121, 0.029, 0.005, cyan),
        (-0.074, 0.016, 0.042, metal),
        (-0.027, 0.023, 0.005, navy),
    ]:
        add(tool, "geom", type="cylinder", pos=vec([0, 0, z]), size=vec([r, h]), rgba=c)
    for i in (-1, 1):
        block(tool, [0, i * 0.0335, -0.019], [0.040, 0.006, 0.004], navy)
        for j in (-1, 1):
            x, y = i * 0.0335, j * 0.0335
            block(tool, [x, y, -0.010], [0.003, 0.003, 0.005], metal)
            block(
                tool,
                [x, y, -0.0025],
                [0.0028, 0.0028, 0.0025],
                gold,
                name=f"tip_{i}_{j}",
                solref=".008 1",
                priority="2",
            )
    block(tool, [0, 0, -0.019], [0.009, 0.033, 0.004], navy)
    # The indexer is a virtual internal fixture. The drive holds the root only.
    cradle = add(world, "body", name="cradle", pos=vec(CENTER))
    axis = add(cradle, "body", name="indexer")
    for b, name, vector in ((cradle, "tilt", "0 1 0"), (axis, "turn", "0 0 1")):
        add(b, "inertial", mass=".35", pos="0 0 0", diaginertia=".005 .005 .005")
        add(b, "joint", name=name, axis=vector, damping="5")
        add(actuators, "position", name=name, joint=name, kp="160")
    add(axis, "geom", type="box", size=".015 .015 .015", rgba=navy, **VIS)
    for i in (-1, 1):
        block(axis, [i * 0.028, 0, 0], [0.0135, 0.006, 0.006], gold, **VIS)
    # Rack graphics. The storage clamps are relative constraints, not mesh parts.
    for p in PARTS:
        b = add(world, "body", name=p.name, pos=vec(p.rack), quat=vec(quat(p.flat)))
        add(b, "freejoint", name=p.name)
        mass = (
            0.035
            if p.name.startswith("panel")
            else 0.050
            if p.name in ("top", "bottom")
            else 0.19
        )
        moment = mass * np.array([0.00084, 0.00084, 0.00166])
        add(b, "inertial", mass=str(mass), pos="0 0 0", diaginertia=vec(moment))
        geometry(b, p)
        block(world, p.rack - [0, 0, 0.019], [0.067, 0.064, 0.008], navy, **VIS)
        block(
            world, p.rack - [0, 0, 0.012], [0.061, 0.058, 0.002], ".21 .29 .36 1", **VIS
        )
        block(
            world,
            p.rack + [0, -0.061, -0.010],
            [0.021, 0.001, 0.001],
            cyan if p.name.startswith("panel") else gold,
            **VIS,
        )
    add_datums(world)
    eq = add(root, "equality")
    for p in PARTS:
        for name, parent in (("rack", "world"), ("tool", "head"), ("mount", p.parent)):
            add(
                eq,
                "weld",
                name=name + "_" + p.name,
                body1=parent,
                body2=p.name,
                active="false",
                solref=".006 1",
                solimp=".98 .99 .001",
                torquescale=".12",
            )
    vis = add(root, "visual")
    add(vis, "global", offwidth="1440", offheight="900")
    add(vis, "quality", offsamples="2", shadowsize="2048")
    add(vis, "map", znear=".003", zfar="5")
    add(
        vis,
        "headlight",
        ambient=".38 .40 .46",
        diffuse=".5 .5 .5",
        specular=".22 .22 .22",
    )
    add(
        world,
        "light",
        pos=".1 -.5 1.4",
        dir=".35 .42 -1",
        diffuse=".72 .69 .64",
        castshadow="true",
    )
    add(
        world,
        "light",
        pos=".8 .6 1",
        dir="-.1 -.6 -1",
        diffuse=".36 .42 .52",
        castshadow="false",
    )
    block(world, [0.60, 0, 0.070], [0.391, 0.313, 0.015], ".047 .077 .113 1", **VIS)
    for radius, z, c in (
        (0.121, 0.107, navy),
        (0.114, 0.13, metal),
        (0.109, 0.131, navy),
        (0.095, 0.132, cyan),
        (0.093, 0.133, navy),
    ):
        add(
            world,
            "geom",
            type="cylinder",
            pos=vec([0.60, 0, z]),
            size=vec([radius, 0.021 if radius == 0.121 else 0.001]),
            rgba=c,
            **VIS,
        )
    return root


class Rejected(ValueError):
    """An attempted grasp or fit did not satisfy the assembly criteria."""


class CubeRig(Arm):
    name = TASK
    gravity = "zero"

    def __init__(self):
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(scene(), encoding="unicode")
        )
        self.data = mj.MjData(m)
        self.scratch = mj.MjData(m)
        self.site = m.site("pinch").id
        self.home = self.ik([0.6, 0, CLEAR], seed=[0, 0.35, 1.6, 0, 1.2, 0])
        self.ids = {
            (kind, p.name): m.equality(kind + "_" + p.name).id
            for p in PARTS
            for kind in ("tool", "mount", "rack")
        }
        self.tips = {m.geom(f"tip_{i}_{j}").id for i in (-1, 1) for j in (-1, 1)}
        self.substeps = round(PERIOD / m.opt.timestep)

    def active(self, kind, p):
        return bool(self.data.eq_active[self.ids[kind, p.name]])

    def pose(self, body):
        b = self.data.body(body)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def switch(self, kind, p, on):
        m, d = self.model, self.data
        i = self.ids[kind, p.name]
        if on:
            # MJCF weld relpose is expressed in the first body's coordinates.
            x, r = self.pose(int(m.eq_obj1id[i]))
            y, s = self.pose(p.name)
            m.eq_data[i, 3:6] = r.T @ (y - x)
            m.eq_data[i, 6:10] = quat(r.T @ s)
        d.eq_active[i] = on

    def reset(self, seed):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:6] = d.ctrl[:6] = self.home
        self.last = np.array([0.6, 0, CLEAR, 0.0, 0.0, 0.0])
        self.samples = []
        self.labels = []
        self.measured = []
        self.record = False
        self.socket = m.geom("socket_frame_px").id
        m.geom_contype[self.socket] = m.geom_conaffinity[self.socket] = 2
        self.log = []
        self.retention = []
        self.clearance = []
        self.released = False
        rng = np.random.default_rng(seed)
        self.offsets = rng.uniform(-1, 1, (10, 4)) * [
            0.003,
            0.003,
            0.0003,
            np.deg2rad(1.5),
        ]
        for p, delta in zip(PARTS, self.offsets, strict=True):
            yaw = Rotation.from_euler("z", delta[3]).as_matrix()
            d.joint(p.name).qpos[:] = np.r_[p.rack + delta[:3], quat(yaw @ p.flat)]
        mj.mj_forward(m, d)
        for p in PARTS:
            self.switch("rack", p, True)
        mj.mj_forward(m, d)

    def complete(self):
        return bool(
            self.released
            and len(self.log) == 10
            and len(self.retention) == HOLD + 1
            and len(self.clearance) == HOLD + 1
            and min(self.clearance) > 0.12
            and [x["name"] for x in self.log] == list(ORDER)
            and (self.relative_errors().max(0) <= np.array([TOL_MM, TOL_DEG])).all()
            and all(
                x["seat"]
                and x["tips"] >= 3
                and x["mm"] <= TOL_MM
                and x["deg"] <= TOL_DEG
                for x in self.log
            )
            and all(
                self.active("mount", p) == (i != 0)
                and not self.active("rack", p)
                and not self.active("tool", p)
                for i, p in enumerate(PARTS)
            )
            and all(x[0] <= TOL_MM and x[1] <= TOL_DEG for x in self.retention)
        )

    def contacts(self, p):
        m, d = self.model, self.data
        tips = set()
        bid = m.body(p.name).id
        for c in d.contact:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.tips and m.geom_bodyid[b] == bid and c.dist <= 0:
                    tips.add(a)
        return len(tips)

    def goal_error(self, p):
        c, q = self.pose("indexer")
        return error(c + q @ p.xyz, q @ p.rot, *self.pose(p.name))

    def relative_errors(self):
        x, r = self.pose(PARTS[0].name)
        q = r @ PARTS[0].rot.T
        origin = x - q @ PARTS[0].xyz
        return np.array(
            [error(origin + q @ p.xyz, q @ p.rot, *self.pose(p.name)) for p in PARTS]
        )

    def step_pose(self, a):
        m, d = self.model, self.data
        if (
            np.shape(a) != (6,)
            or not np.isfinite(a).all()
            or np.any(a[:3] < [0.29, -0.26, 0.14])
            or np.any(a[:3] > [0.91, 0.26, 0.41])
            or abs(a[3]) > 0.10
            or np.max(abs(a[4:] - d.ctrl[6:])) > 0.24
        ):
            raise Rejected("pose_range")
        yaw = Rotation.from_euler("z", a[3]).as_matrix()
        q = self.ik(a[:3], yaw @ DOWN, seed=d.ctrl[:6])
        if (
            np.max(abs(q - d.qpos[:6])) > 0.35
            or not np.isfinite(q).all()
            or np.any(q < m.jnt_range[:6, 0])
            or np.any(q > m.jnt_range[:6, 1])
        ):
            raise Rejected("joint_range")
        d.ctrl[:6] = q
        d.ctrl[6:] = a[4:]
        mj.mj_step(m, d, nstep=self.substeps)
        mj.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable physics")
        if self.phase not in ("home", "verify"):
            self.labels.append((self.index, self.phase, a.copy()))
        if self.record:
            self.samples.append(
                (
                    self.index,
                    self.phase,
                    d.time,
                    d.qpos.copy(),
                    d.ctrl.copy(),
                    d.eq_active.copy(),
                )
            )

    def move(self, phase, target, n):
        self.phase = phase
        for t in np.arange(1, n + 1) / n:
            u = t**3 * (10 + t * (-15 + 6 * t))
            self.step_pose(self.last + u * (target - self.last))
        self.last = target

    def settle(self, n):
        for _ in range(n):
            self.step_pose(self.last)

    def capture(self, p):
        if (
            self.contacts(p) < 3
            or not self.active("rack", p)
            or any(self.active("tool", x) for x in PARTS)
        ):
            raise Rejected("grasp_contact")
        self.switch("tool", p, True)
        self.switch("rack", p, False)

    def seated(self, p):
        m = self.model
        ids = {m.geom(k + "_" + p.name).id for k in ("button", "socket")}
        if any({c.geom1, c.geom2} == ids and c.dist <= 0 for c in self.data.contact):
            return "datum"
        intended = {m.body(p.name).id, m.body(p.parent).id}
        if any(
            {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} == intended and c.dist <= 0
            for c in self.data.contact
        ):
            return "surface"
        return None

    def mount(self, p):
        if (
            self.index != len(self.log)
            or PARTS[self.index].name != p.name
            or not self.active("tool", p)
            or self.active("mount", p)
            or self.active("rack", p)
            or any(not self.active("mount", x) for x in PARTS[: self.index])
        ):
            raise Rejected("assembly_order")
        mm, deg = self.goal_error(p)
        self.observed.update(mm=mm, deg=deg)
        if not (mm <= TOL_MM and deg <= TOL_DEG):
            raise Rejected("fit_error")
        self.observed["seat"] = self.seated(p)
        if not self.observed["seat"]:
            raise Rejected("no_seat_contact")
        v = self.data.joint(p.name).qvel
        self.observed.update(
            speed_mm_s=float(np.linalg.norm(v[:3]) * 1000),
            spin_deg_s=float(np.rad2deg(np.linalg.norm(v[3:]))),
        )
        if np.linalg.norm(v[:3]) > 0.002 or np.linalg.norm(v[3:]) > 0.02:
            raise Rejected("moving_at_fit")
        self.switch("mount", p, True)
        self.switch("tool", p, False)

    def place(self, p, measurement):
        pick = np.r_[p.rack, 0.0] + measurement
        pick[2] += p.thickness - 0.00018
        dst = np.r_[p.target, 0.0]
        dst[2] += p.thickness - 0.00018
        angles = p.angles.copy()
        angles[1] += 2 * np.pi * round((self.last[5] - angles[1]) / (2 * np.pi))

        def target(a, z):
            return np.r_[a[:2], z, a[3], angles]

        self.move("index", target(pick, CLEAR), 36)
        self.move("approach", target(pick, pick[2] + 0.012), 27)
        self.move("touch", target(pick, pick[2]), 12)
        self.settle(9)
        self.observed.update(
            tips=self.contacts(p), pickup_z_mm=float(1000 * (self.tcp[2] - pick[2]))
        )
        self.capture(p)
        self.move("lift", target(pick, CLEAR), 28)
        self.move("carry", target(dst, CLEAR), 36)
        self.move("lower", target(dst, dst[2] + 0.011), 22)
        self.move("fit", target(dst, dst[2]), 13)
        self.settle(9)
        self.mount(p)
        self.move("withdraw", target(dst, CLEAR), 21)
        self.log.append(dict(self.observed, end_s=float(self.data.time)))

    def imitate(self, p, commands, phases):
        # Only the learned pose trajectory and recorded phase transitions are
        # available here. The same contact and fit interlocks remain in force.
        for k, (command, phase) in enumerate(zip(commands, phases, strict=True)):
            self.phase = str(phase)
            if k and phases[k - 1] != phase:
                if phase == "lift":
                    self.observed.update(
                        tips=self.contacts(p),
                        pickup_z_mm=float(1000 * (self.tcp[2] - self.last[2])),
                    )
                    self.capture(p)
                elif phase == "withdraw":
                    self.mount(p)
            self.step_pose(command)
            self.last = command
        if not self.active("mount", p) or self.active("tool", p):
            raise Rejected("unfinished_cycle")
        self.log.append(dict(self.observed, end_s=float(self.data.time)))

    def run(self, seed=0, noise=0.0, record=False, verbose=False, policy=None):
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("invalid noise")
        self.reset(seed)
        self.record = record
        rng = np.random.default_rng([seed, 995])
        try:
            for self.index, p in enumerate(PARTS):
                self.observed = {"name": p.name}
                xyz, r = self.pose(p.name)
                yaw = Rotation.from_matrix(r @ p.flat.T).as_rotvec()[2]
                measured = np.r_[xyz - p.rack, yaw] + rng.normal(
                    size=4
                ) * noise * np.array([0.001, 0.001, 0.0001, np.pi / 180])
                self.measured.append(measured)
                if policy is None:
                    self.place(p, measured)
                else:
                    self.imitate(p, *policy(self.index, measured))
                if verbose:
                    print(self.log[-1], flush=True)
            self.move(
                "home",
                np.array(
                    [
                        0.37,
                        0.0,
                        CLEAR,
                        0.0,
                        0.0,
                        2 * np.pi * round(self.last[5] / (2 * np.pi)),
                    ]
                ),
                52,
            )
            self.settle(14)
            self.switch("mount", PARTS[0], False)
            # Retract the fixture's datum as well as opening its clamp.
            self.model.geom_contype[self.socket] = self.model.geom_conaffinity[
                self.socket
            ] = 0
            mj.mj_forward(self.model, self.data)
            self.released = True
            self.phase = "verify"
            for tick in range(HOLD + 1):
                if tick:
                    # Apply a 40 ms pulse to one panel, then check the unanchored shell.
                    self.data.body("panel_ny").xfrc_applied[2] = (
                        0.03 if tick == 1 else 0.0
                    )
                    self.step_pose(self.last)
                self.clearance.append(
                    min(
                        float(np.linalg.norm(self.tcp - self.pose(p.name)[0]))
                        for p in PARTS
                    )
                )
                self.retention.append(self.relative_errors().max(0).tolist())
            reason = "success" if self.complete() else "retention"
        except Rejected as e:
            reason = str(e)
        return dict(
            task=TASK,
            policy="scripted" if policy is None else "bc",
            seed=seed,
            noise=noise,
            success=reason == "success",
            reason=reason,
            steps=len(self.log),
            parts=self.log,
            attempt=self.observed,
            time_s=float(self.data.time),
            retention=self.retention,
            clearance_m=self.clearance,
        )
