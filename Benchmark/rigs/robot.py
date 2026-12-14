"""MuJoCo models for the two study rigs. World coordinates are relative to the worktop."""

import xml.etree.ElementTree as ET
from copy import deepcopy

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from assembly.carrier import duplicate, smooth
from assembly.control import DOWN, HOME, Arm, IKError
from assembly.scene import DT, TASKS, VIS, box, compose, vec
from Benchmark.leo.orbit import FORCE_DT, OrbitalArm

STEEL = ".56 .62 .68"
DARK = ".105 .14 .18"
# Local Z faces outwards from the two ends of the crossbar. Seeds select the elbows-out branch.
SEEDS = (
    [-0.218, 1.254, 1.814, 1.353, -1.555, -0.072],
    [0.235, 0.575, 1.98, 1.768, 1.442, 0.574],
)
TCP2 = np.array([0.60, 0.365, 0.29])
BRACE = np.array([0, 0.22, 0.060])


def cylinder(parent, pos, radius, half, color, **kw):
    return ET.SubElement(
        parent,
        "geom",
        type="cylinder",
        pos=vec(pos),
        size=vec([radius, half]),
        rgba=color + " 1",
        **kw,
    )


def platform(root, twin):
    world = root.find("worldbody")
    # A stationary external RGB-D camera, even while rolling up to the bench.
    world.find("camera[@name='overhead']").set("mode", "fixed")
    ET.SubElement(
        world,
        "camera",
        name="observer",
        mode="fixed",
        pos="2.53 -.67 1.36",
        xyaxes=".67 2.18 0 -1 .307 2.55",
        fovy="35",
    )
    ET.SubElement(root, "statistic", extent="2.6", center=".42 0 .25")
    root.find("visual/map").attrib.update(znear=".005", zfar="4")
    root.find("visual").append(ET.Element("global", offwidth="1280", offheight="880"))
    base = world.find("geom[@mesh='A0912_0_0']")
    link = world.find("body[@name='link_1']")
    world.remove(base)
    world.remove(link)
    carrier = ET.Element("body", name="rig", mocap="true")
    world.insert(0, carrier)
    ET.SubElement(
        root.find("asset"), "material", name="orange_tip", rgba=".97 .40 .055 1"
    )
    for g in link.iter("geom"):
        if g.get("mesh") == "pad" and g.get("class") == "visual":
            g.set("material", "orange_tip")
    for name, col in (
        ("metal", ".86 .88 .9"),
        ("blue", ".69 .76 .84"),
        ("sky_blue", ".055 .30 .82"),
    ):
        root.find(f"asset/material[@name='{name}']").set(
            "rgba", (col if twin else DARK) + " 1"
        )
    if twin:
        box(carrier, (0.035, 0, 0.016), (0.126, 0.133, 0.016), DARK, name="foot")
        cylinder(carrier, (0.035, 0, 0.37), 0.074, 0.34, STEEL, name="mast")
        cylinder(
            carrier,
            (0.035, 0, 0.735),
            0.094,
            0.145,
            DARK,
            euler="1.570796327 0 0",
            name="crossbar",
        )
        for sign in [-1, 1]:
            cylinder(
                carrier,
                (0.035, sign * 0.118, 0.735),
                0.097,
                0.012,
                ".08 .29 .82",
                euler="1.570796327 0 0",
                **VIS,
            )
            for s in [-1, 1]:
                cylinder(
                    carrier,
                    (0.035 + sign * 0.102, s * 0.102, 0.035),
                    0.011,
                    0.005,
                    STEEL,
                    **VIS,
                )
        for i, sign in enumerate([-1, 1]):
            mount = ET.SubElement(
                carrier,
                "body",
                name=f"mount{i}",
                pos=vec([0.035, sign * 0.145, 0.735]),
                euler=vec([-sign * np.pi / 2, 0, 0]),
            )
            mount.extend([deepcopy(base), duplicate(link) if i else link])
        for tag in ("contact", "equality", "actuator", "tendon"):
            group = root.find(tag)
            group.extend([duplicate(c) for c in list(group)])
    else:
        from .ground import mobile

        mobile(carrier).extend([base, link])
    # Same fixed, instrumented receiver tab on the ground for both rigs.
    b = world.find("body[@name='B']")
    box(b, (0, 0.149, -0.017), (0.012, 0.071, 0.012), STEEL)
    box(
        b,
        (0, 0.22, 0.028),
        (0.017, 0.016, 0.054),
        ".9 .45 .09",
        name="brace",
        friction="1 .005 .0001",
    )
    return root


def tree(task, rig):
    space = task in TASKS
    if rig not in ("dual", "amr") or (space and rig != "dual"):
        raise ValueError("Space DexBench uses the T-mounted pair only")
    if space:
        root = compose(task, "zero")
        root.find("worldbody/geom[@name='earth_reference']").set("group", "5")
        box(
            root.find("worldbody"),
            (0.38, 0, -0.033),
            (0.57, 0.53, 0.032),
            ".18 .24 .33",
            group="2",
        )
    else:
        from .ground import workstation

        root = workstation(task, rig)
    return platform(root, rig == "dual")


class Rig(Arm):
    def __init__(self, task, rig="dual"):
        self.name, self.rig = task, rig
        self.space = task in TASKS
        self.gravity = "zero" if self.space else "earth"
        self.task = TASKS.get(task)
        self.xml = tree(task, rig)
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(self.xml, encoding="unicode")
        )
        self.data, self.scratch = mj.MjData(m), mj.MjData(m)
        self.twin = rig == "dual"
        self.prefixes = ["", "arm2_"] if self.twin else [""]
        self.sites = [m.site(p + "pinch").id for p in self.prefixes]
        self.site = self.sites[0]
        self.offsets = [m.joint(p + "joint_1").qposadr[0] for p in self.prefixes]
        self.dofs = [m.joint(p + "joint_1").dofadr[0] for p in self.prefixes]
        self.substeps = round(DT / m.opt.timestep)
        self.payload = m.body("payload").id
        self.bodies = np.flatnonzero(
            (m.body_rootid == self.payload) & (m.body_mass > 0)
        )
        self.masses = m.body_mass[self.bodies, None]
        self.block = round(FORCE_DT / m.opt.timestep)
        self.cam = m.camera("overhead").id
        assert (
            m.cam_bodyid[self.cam] == 0
            and m.cam_mode[self.cam] == mj.mjtCamLight.mjCAMLIGHT_FIXED
        )
        self.camera_pose = np.r_[
            m.cam_pos[self.cam],
            Rotation.from_quat(np.roll(m.cam_quat[self.cam], -1)).as_matrix().ravel(),
        ]
        self.pad_ids = (
            {m.body("arm2_" + s + "_pad").id for s in ("left", "right")}
            if self.twin
            else set()
        )
        self.mocaps = {n: m.body(n).mocapid[0] for n in ["rig", "A", "B"]}
        self.arm_id = np.zeros(m.ngeom, dtype=int)
        for g, bid in enumerate(m.geom_bodyid):
            name = m.body(bid).name
            if name.startswith("arm2_"):
                self.arm_id[g] = 2
            elif name.startswith(("link_", "base", "left_", "right_")):
                self.arm_id[g] = 1
        self.jac = np.empty((6, m.nv))

    def ik(self, xyz, rotation=DOWN, seed=None, side=0):
        """Damped least squares. Use FK only, never run collision solving on intermediate IK iterates."""
        m, d = self.model, self.scratch
        offset, idx, site = self.offsets[side], self.dofs[side], self.sites[side]
        bid = m.site_bodyid[site]
        q = d.qpos[offset : offset + 6]
        q[:] = self.last[side][:6] if seed is None else seed
        for _ in range(55):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            rot = d.xmat[bid].reshape(3, 3)
            actual = d.xpos[bid] + rot @ m.site_pos[site]
            error = np.concatenate(
                [xyz - actual, Rotation.from_matrix(rotation @ rot.T).as_rotvec()]
            )
            if np.linalg.norm(error) < 1.0e-6:
                return q.copy()
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], actual, bid)
            j = self.jac[:, idx : idx + 6]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), error)
            q += dq / max(1.0, abs(dq).max() / 0.22)
            np.clip(q, *m.jnt_range[m.dof_jntid[idx : idx + 6]].T, out=q)
        raise IKError("ik_unreachable")

    def check_camera(self):
        cam = self.data.camera(self.cam)
        err = float(abs(np.r_[cam.xpos, cam.xmat] - self.camera_pose).max())
        self.max_camera_error = max(err, self.max_camera_error)
        self.camera_checks += 1
        if err > 1.0e-12:
            raise RuntimeError("policy camera moved")

    def reset_row(self, row, record=None):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.max_camera_error = 0.0
        self.camera_checks = 0
        self.holds = 0
        self.unexpected = set()
        self.drive_m = 0.0
        self.base = np.zeros(3)
        if self.space:
            draw = row["variations"]
            self.start, self.goal = np.array(draw["decks_m"]).reshape(2, 3)
            self.phase = np.deg2rad(draw["phase_deg"])
            d.mocap_pos[self.mocaps["A"]] = self.start
            d.mocap_pos[self.mocaps["B"]] = self.goal
            d.joint("payload_free").qpos[:3] = self.start
        else:
            from .ground import arrange

            arrange(self, row)
        self.scratch.mocap_pos[:] = d.mocap_pos
        self.scratch.mocap_quat[:] = d.mocap_quat
        self.last = []
        for i, off in enumerate(self.offsets):
            q = self.ik(
                TCP2 if i else HOME,
                seed=SEEDS[i] if self.twin else [0, 0.35, 1.6, 0, 1.2, 1.57],
                side=i,
            )
            self.last.append(np.r_[q, 0.0])
            d.qpos[off : off + 6] = q
            d.ctrl[i * 7 : i * 7 + 6] = q
        self.home = self.last[0][:6].copy()
        if not self.twin:
            from .ground import drive

            drive(self, record)
        mj.mj_step(m, d, nstep=self.substeps * 2)
        if self.space:
            d.joint("payload_free").qvel[:3] = draw["velocity_m_s"]
        mj.mj_forward(m, d)
        self.check_camera()

    def command(self, cmd, side):
        off = self.offsets[side]
        if (
            np.shape(cmd) != (7,)
            or not np.isfinite(cmd).all()
            or not 0 <= cmd[6] <= 1
            or abs(cmd[:6] - self.data.qpos[off : off + 6]).max() > 0.35
        ):
            raise ValueError("joint_step_limit")
        self.data.ctrl[side * 7 : side * 7 + 7] = np.r_[cmd[:6], cmd[6] * 255]
        self.last[side] = cmd

    def step_pair(self, action, brace, tick):
        previous = self.data.ctrl.copy()
        self.command(action, 0)
        if self.twin:
            target = TCP2 + (brace - TCP2) * smooth((tick + 1) / 14)
            q = self.ik(target, side=1) if tick < 14 else self.last[1][:6]
            self.command(np.r_[q, 0.73 * smooth((tick - 14) / 7)], 1)
        m, d = self.model, self.data
        # 10 Hz references interpolated to 100 Hz to limit impacts on the pads.
        goal = d.ctrl.copy()
        previous[6::7] = goal[6::7]  # Preserve the calibrated 2F-85 step response.
        for j in range(1, 11):
            d.ctrl[:] = previous + (goal - previous) * (j / 10)
            if self.space:
                OrbitalArm.advance(self, self.block)
            else:
                mj.mj_step(m, d, nstep=self.block)
        if not self.space:
            mj.mj_forward(m, d)
        self.check_camera()
        pads = set()
        for u, v in d.contact.geom:
            if self.arm_id[u] == 0:
                u, v = v, u
            if not self.arm_id[u]:
                continue
            if self.arm_id[u] != self.arm_id[v] and self.arm_id[v]:
                self.unexpected.add("arm_arm")
            if m.geom(v).name == "brace" and m.geom_bodyid[u] in self.pad_ids:
                pads.add(m.geom_bodyid[u])
            if m.geom(v).name in ("crossbar", "mast", "chassis", "worktop"):
                self.unexpected.add("arm_station")
        self.holds += int(self.twin and pads == self.pad_ids)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError("invalid MuJoCo state")
