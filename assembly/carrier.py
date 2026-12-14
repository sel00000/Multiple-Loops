"""A-layout, two A0912s and two 2F-85s on one freely moving service satellite."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .control import DOWN, Arm
from .scene import DT, GOLD, ROOT, STEEL, TASKS, VIS, box, compose, layout, vec

CONFIG = json.loads((ROOT / "design/orbit/layouts.json").read_text(encoding="utf8"))
MOUNTS = np.array(CONFIG["A"]["bases"])
SPAN = float(np.linalg.norm(MOUNTS[0, :3] - MOUNTS[1, :3]))
BUS = np.array([SPAN / 2, 0, -CONFIG["body_m"][2] / 2 - MOUNTS[0, 2]])
SUPPORT = np.array([0.395, 0, 0.060])
PREFIX = "arm2_"


def duplicate(element):
    """Only instance names are scoped. Both robots share materials, meshes and classes."""
    other = deepcopy(element)
    for child in other.iter():
        for key in ("name", "body1", "body2", "joint", "joint1", "joint2", "tendon"):
            if child.get(key):
                child.set(key, PREFIX + child.get(key))
    return other


def chassis(root):
    world = root.find("worldbody")
    bus = ET.SubElement(world, "body", name="carrier", pos=vec(BUS))
    ET.SubElement(bus, "freejoint", name="carrier_free")
    # Effective mass and inertia include wings and internal equipment, excluding both arms.
    ET.SubElement(bus, "inertial", pos="0 0 0", mass="900", diaginertia="880 1900 2100")
    box(bus, (0, 0, 0), np.array(CONFIG["body_m"]) / 2, ".16 .23 .32", name="hull", group="2")
    for x in np.arange(-3, 4) * 0.446:
        for y in np.arange(-2, 3) * 0.463:
            box(bus, (x, y, 0.803), (0.218, 0.226, 0.003), ".31 .40 .48", group="2", **VIS)
        for s in (-1, 1):
            box(bus, (x, s * 1.206, 0), (0.21, 0.008, 0.7), GOLD, group="2", **VIS)
    for s in (-1, 1):
        box(bus, (s * 3.9, 0, 0), (2.31, 0.052, 0.07), STEEL, group="2")
        for n in range(4):
            for d in (-1, 1):
                x = s * (2.68 + 1.014 * n)
                y = d * 0.625
                box(bus, (x, y, 0), (0.49, 0.605, 0.026), ".05 .14 .34", group="2")
                for k in range(-3, 4):
                    box(bus, (x + k * 0.147, y, 0.028), (0.002, 0.603, 0.001), STEEL, group="2", **VIS)
                for k in range(-4, 5):
                    box(bus, (x, y + k * 0.147, 0.028), (0.489, 0.002, 0.001), STEEL, group="2", **VIS)
        for d in (-1, 1):
            ET.SubElement(
                bus,
                "geom",
                type="cylinder",
                pos=vec((s * 1.52, d * 1.12, 0.824)),
                size=".046 .045",
                group="2",
                rgba=".44 .54 .7 1",
                **VIS,
            )
    # Both link_1 trees, drives, closed kinematic loops and contact exclusions are retained.
    base = world.find("geom[@mesh='A0912_0_0']")
    tree = world.find("body[@name='link_1']")
    world.remove(base)
    world.remove(tree)
    for i, (x, y, z, yaw) in enumerate(MOUNTS):
        name = f"mount_{i + 1}"
        station = ET.SubElement(
            bus,
            "body",
            name=name,
            pos=vec([x, y, z + CONFIG["body_m"][2] / 2]),
            euler=vec([0, 0, np.deg2rad(yaw)]),
        )
        ET.SubElement(
            station,
            "geom",
            type="cylinder",
            size=".155 .04",
            pos="0 0 -.04",
            group="2",
            rgba=".05 .72 .95 1" if not i else "1 .45 .04 1",
        )
        station.extend([deepcopy(base), duplicate(tree) if i else tree])
    for tag in ("contact", "equality", "actuator", "tendon"):
        section = root.find(tag)
        section.extend([duplicate(child) for child in list(section)])
    # Keep joint and actuator order independent of the workpiece model.
    world.remove(bus)
    world.insert(0, bus)
    return bus


def _orbital_targets(root, paired):
    world = root.find("worldbody")
    a, b, part = [world.find(f"body[@name='{n}']") for n in ("A", "B", "payload")]
    if paired:
        # Replicate the free, fully detailed OreSat grasp assembly, not the fixture under it.
        world.remove(a)
        world.remove(b)
        second = duplicate(part)
        second.set("name", "target2")
        world.append(second)
        for target in (part, second):
            for sign, c in ((1, ".99 .005 .025"), (-1, ".005 .94 .98")):
                box(target, (sign * 0.038, 0, 0.114), (0.009, 0.009, 0.001), c, group="4", **VIS)
        world.find("camera[@name='overhead']").attrib.update(pos=".78 0 1.23", xyaxes="1 0 0 0 1 0")
        world.find("geom[@name='earth_reference']").attrib.update(
            pos="1.656 .639 -1.77", xyaxes="1 0 0 0 1 0"
        )
    else:
        # A is a feeder. B is a second free satellite, with a side grip for the opposing arm.
        b.attrib.pop("mocap")
        b.insert(0, ET.Element("freejoint", name="receiver_free"))
        b.insert(1, ET.Element("inertial", pos="0 0 -.04", mass="1.15", diaginertia=".006 .009 .009"))
        box(
            b,
            ((0.081 + SUPPORT[0]) / 2, 0, -0.018),
            ((SUPPORT[0] - 0.081) / 2, 0.012, 0.012),
            STEEL,
            mass=".02",
        )
        box(
            b,
            (SUPPORT[0], 0, 0.021),
            (0.017, 0.016, 0.068),
            ".88 .42 .12",
            mass=".02",
            name="support_grip",
            friction="1 .005 .0001",
        )
    return root


def model_tree(task, paired=False):
    if paired and task != "satellite_join":
        raise ValueError("both spinning targets must use the OreSat model")
    tree = compose(task, "zero")
    chassis(tree)
    _orbital_targets(tree, paired)
    # Decouple depth projection precision from the length of the two solar wings.
    tree.find("visual/map").attrib.update(znear=".0007", zfar="2")
    ET.SubElement(tree, "statistic", center=".78 0 .1", extent="2.6")
    return tree


def export_xml(path, task="satellite_join", paired=True):
    import os

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tree = model_tree(task, paired)
    # Set non-overlapping initial positions even for viewers that ignore keyframes.
    if paired:
        tree.find("worldbody/body[@name='payload']").set("pos", ".60 -.004 .12")
        tree.find("worldbody/body[@name='target2']").set("pos", ".96 .004 .12")
    else:
        start, goal = layout("test", 40)
        for name, xyz in (("A", start), ("B", goal), ("payload", start)):
            tree.find(f"worldbody/body[@name='{name}']").set("pos", vec(xyz))
    twin = Carrier(task, paired=paired)
    twin.reset(40)
    d = twin.data
    if paired:
        d.joint("payload_free").qvel[5] = np.pi / 10
        d.joint("arm2_payload_free").qvel[5] = np.pi / 10
        d.joint("arm2_payload_free").qpos[3:] = [np.cos(np.deg2rad(35)), 0, 0, np.sin(np.deg2rad(35))]
    ET.SubElement(
        ET.SubElement(tree, "keyframe"),
        "key",
        name="ready",
        qpos=vec(d.qpos),
        qvel=vec(d.qvel),
        ctrl=vec(d.ctrl),
    )
    tree.find("compiler").set("meshdir", os.path.relpath(ROOT / "models", path.parent))
    texture = tree.find("asset/texture[@name='blue_marble']")
    texture.set("file", os.path.relpath(texture.get("file"), path.parent))
    ET.indent(tree)
    path.write_text(ET.tostring(tree, encoding="unicode"), encoding="utf8")
    mj.MjModel.from_xml_path(str(path))


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 + u * (6 * u - 15))


def rotation_z(yaw):
    return Rotation.from_euler("z", yaw).as_matrix()


class Carrier:
    """World axes coincide with the nominal left mount. Never reset the bus after initialization."""

    def __init__(self, task="satellite_join", paired=False, stabilize=True, retention_n=0.0):
        self.name, self.task, self.gravity = task, TASKS[task], "zero"
        self.paired, self.stabilize = paired, stabilize
        if not np.isfinite(retention_n) or retention_n < 0 or (paired and retention_n):
            raise ValueError("Retention requires a receiving deck and a nonnegative force")
        self.retention_n = retention_n
        self.solver = Arm(task, "zero")
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(model_tree(task, paired), encoding="unicode")
        )
        self.data = mj.MjData(m)
        self.bus = m.body("carrier").id
        self.site = m.site("pinch").id
        self.q = [int(m.jnt_qposadr[m.joint(prefix + "joint_1").id]) for prefix in ("", PREFIX)]
        self.v = [int(m.jnt_dofadr[m.joint(prefix + "joint_1").id]) for prefix in ("", PREFIX)]
        self.sample_steps = round(0.01 / m.opt.timestep)
        self.hold_limit = 24.0
        self.observe_command = None
        self.reset()

    def reset(self, index=0, split="test"):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.start, self.goal = layout(split, index)
        if self.paired:
            self.start = np.array([0.60, -0.004, 0.12])
            self.goal = np.array([0.96, 0.004, 0.12])
            starts = [np.array([0.45, -0.26, 0.41]), np.array([0.45, -0.26, 0.41])]
            d.joint(PREFIX + "payload_free").qpos[:3] = self.goal
        else:
            d.mocap_pos[0] = self.start
            d.joint("receiver_free").qpos[:3] = self.goal
            starts = [
                np.array([0.6, 0, 0.37]),
                np.array([SPAN - self.goal[0] - SUPPORT[0], -self.goal[1], 0.32]),
            ]
        d.joint("payload_free").qpos[:3] = self.start
        self.commands = []
        for i, p in enumerate(starts):
            q = self.solver.ik(p, seed=self.solver.home)
            d.qpos[self.q[i] : self.q[i] + 6] = q
            self.commands.append(np.r_[q, 0.0])
        d.ctrl[:] = np.concatenate(self.commands)
        self.angles = []
        self.forces = []
        self.unexpected = set()
        self.engaged = False
        self.parks = starts
        mj.mj_forward(m, d)

    @property
    def state(self):
        d = self.data
        grip = np.mean([d.joint(s + "_driver_joint").qpos[0] for s in ("left", "right")])
        return np.r_[d.qpos[self.q[0] : self.q[0] + 6], np.clip(grip / 0.8, 0, 1)]

    @property
    def tcp(self):
        return self.data.site("pinch").xpos.copy()

    def ik(self, xyz, rotation=DOWN, seed=None, side=0):
        """Compensate measured spacecraft motion at the base before solving each local IK."""
        mount = self.data.body(f"mount_{side + 1}")
        R = mount.xmat.reshape(3, 3)
        local = R.T @ (np.asarray(xyz) - mount.xpos)
        if seed is None:
            seed = self.commands[side][:6]
        return self.solver.ik(local, R.T @ rotation, seed)

    def regulate(self):
        d = self.data
        b = d.body("carrier")
        R = b.xmat.reshape(3, 3)
        rot = Rotation.from_matrix(R).as_rotvec()
        vel = d.joint("carrier_free").qvel
        self.angles.append(float(np.rad2deg(np.linalg.norm(rot))))
        # Aggregate opposed thruster effect. These are bounded world-frame simulation wrenches.
        torque = np.clip(-5200 * rot - 5500 * (R @ vel[3:]), -self.hold_limit, self.hold_limit)
        force = np.clip(-1500 * (b.xpos - BUS) - 1750 * vel[:3], -32, 32)
        wrench = np.r_[force, torque] if self.stabilize else np.zeros(6)
        d.xfrc_applied[self.bus] = wrench
        self.forces.append(wrench)

    def update_retention(self):
        """Optional passive pull at the mating surfaces. Never translate or rotate either body."""
        m, d = self.model, self.data
        part, deck = d.body("payload"), d.body("B")
        for body in (part, deck):
            d.xfrc_applied[body.id] = 0
        if not self.engaged:
            # A short-range coupler can engage only after actual contact with the receiving face.
            face = m.geom("B_deck").id
            self.engaged = any(
                face in pair and part.id in m.body_rootid[m.geom_bodyid[pair]] for pair in d.contact.geom
            )
        if not self.engaged:
            return
        separation = deck.xmat.reshape(3, 3).T @ (part.xpos - deck.xpos)
        if abs(separation[2]) >= 0.003 or np.linalg.norm(separation[:2]) > 0.020:
            self.engaged = False
            return
        # Normal component only. Equal and opposite loads at the same world point
        # preserve the pair's total linear and angular momentum.
        force = self.retention_n * (1 - max(0.0, separation[2]) / 0.003) * deck.xmat.reshape(3, 3)[:, 2]
        point = (part.xpos + deck.xpos) * 0.5
        for body, load in ((part, -force), (deck, force)):
            d.xfrc_applied[body.id] = np.r_[load, np.cross(point - body.xipos, load)]

    def step(self, commands, roll_rates=(0.0, 0.0), smooth_roll=False):
        m, d = self.model, self.data
        control = np.asarray(commands, dtype=float).copy()
        for i in (0, 1):
            q = control[i, :6]
            if (
                not np.isfinite(control[i]).all()
                or np.any(abs(q - self.commands[i][:6]) > 0.35)
                or not 0 <= control[i, 6] <= 1
                or np.any(abs(q) > self.solver.model.jnt_range[:6, 1])
            ):
                raise ValueError(f"arm {i + 1} command exceeds range")
        if self.observe_command is not None:
            self.observe_command(control, np.asarray(roll_rates))
        self.commands = control.copy()
        control[:, 6] *= 255.0
        d.ctrl[:] = control.ravel()
        for j in range(10):
            # Interpolate continuous wrist roll through the 100 ms policy interval.
            self.regulate()
            if self.retention_n:
                self.update_retention()
            if smooth_roll:
                # Send a continuous wrist ramp through every integration step for sustained spin.
                for n in range(self.sample_steps):
                    dt = j * 0.01 + (n + 1) * m.opt.timestep - DT + 0.028
                    d.ctrl[5] = control[0, 5] - roll_rates[0] * dt
                    d.ctrl[12] = control[1, 5] - roll_rates[1] * dt
                    mj.mj_step(m, d)
            else:
                d.ctrl[[5, 12]] = control[:, 5] - np.asarray(roll_rates) * ((j + 1) * 0.01 - DT + 0.028)
                mj.mj_step(m, d, nstep=self.sample_steps)
            self.check_contacts()
        mj.mj_forward(m, d)

    def check_contacts(self):
        m = self.model
        for a, b in self.data.contact.geom:
            x, y = m.geom_bodyid[[a, b]]
            if self.bus not in m.body_rootid[[x, y]]:
                continue
            names = [m.body(x).name, m.body(y).name]
            if any(n.endswith("_pad") for n in names) and not all(m.body_rootid[[x, y]] == self.bus):
                continue
            self.unexpected.add("/".join(names))

    def bus_metrics(self):
        d = self.data
        return {
            "control": self.stabilize,
            "peak_deg": max(self.angles),
            "final_deg": self.angles[-1],
            "translation_mm": float(np.linalg.norm(d.body("carrier").xpos - BUS) * 1000),
            "peak_torque_per_axis_Nm": float(np.max(np.abs(self.forces), axis=0)[3:].max()),
            "unexpected_contacts": sorted(self.unexpected),
            "warnings": int(d.warning.number.sum()),
        }

    def bilateral(self, side, target):
        m = self.model
        wanted = {m.body(("" if not side else PREFIX) + s + "_pad").id for s in ("left", "right")}
        root = m.body(target).id
        touching = set()
        for a, b in self.data.contact.geom:
            x, y = m.geom_bodyid[[a, b]]
            if m.body_rootid[x] == root:
                touching.add(y)
            if m.body_rootid[y] == root:
                touching.add(x)
        return wanted.issubset(touching)


if __name__ == "__main__":
    for stem, mode in (("paired", True), ("assembly", False)):
        export_xml(ROOT / "models/orbit" / (stem + ".xml"), paired=mode)
