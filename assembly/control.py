"""Cartesian planning and joint setpoint control for the simulated A0912."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import DT, TASKS, build, layout

DOWN = np.diag([-1.0, 1.0, -1.0])
HOME = np.array([0.60, 0.0, 0.37])


class IKError(ValueError):
    pass


class Arm:
    def __init__(self, name, gravity="earth"):
        self.name, self.task = name, TASKS[name]
        self.gravity = gravity
        self.model = m = build(name, gravity)
        self.data, self.scratch = mj.MjData(m), mj.MjData(m)
        self.site = m.site("pinch").id
        self.substeps = round(DT / m.opt.timestep)
        self.home = self.ik(HOME, seed=[0, 0.35, 1.6, 0, 1.2, 1.57])

    def ik(self, xyz, rotation=DOWN, seed=None):
        """Damped least squares with an SO(3) error, warm-started along the path."""
        m, d = self.model, self.scratch
        q = d.qpos[:6]
        q[:] = self.data.qpos[:6] if seed is None else seed
        jac = np.empty((6, m.nv))
        for _ in range(50):
            mj.mj_fwdPosition(m, d)
            error = np.r_[
                xyz - d.site_xpos[self.site],
                Rotation.from_matrix(rotation @ d.site_xmat[self.site].reshape(3, 3).T).as_rotvec(),
            ]
            if np.linalg.norm(error) < 1e-5:
                return q.copy()
            mj.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
            j = jac[:, :6]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), error)
            q += dq / max(1.0, np.abs(dq).max() / 0.22)
            np.clip(q, *m.jnt_range[:6].T, out=q)
        raise IKError(f"unreachable pose {xyz}")

    def reset(self, split, index):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.start, self.goal = layout(split, index)
        d.mocap_pos[:] = [self.start, self.goal]
        d.joint("payload_free").qpos[:3] = self.start
        d.qpos[:6] = d.ctrl[:6] = self.home
        mj.mj_step(m, d, nstep=self.substeps * 2)
        mj.mj_forward(m, d)

    @property
    def tcp(self):
        return self.data.site_xpos[self.site].copy()

    @property
    def state(self):
        d = self.data
        a = np.mean([d.joint(side + "_driver_joint").qpos[0] for side in ("left", "right")])
        return np.r_[d.qpos[:6], np.clip(a / 0.8, 0.0, 1.0)]

    def command_tcp(self, action):
        self.scratch.qpos[:6] = action[:6]
        mj.mj_fwdPosition(self.model, self.scratch)
        return self.scratch.site_xpos[self.site].copy()

    def set_command(self, action):
        """Validate and set a position target before regular or instrumented integration."""
        if np.shape(action) != (7,) or not np.isfinite(action).all():
            raise ValueError("invalid command")
        if (
            np.any(np.abs(action[:6] - self.data.qpos[:6]) > 0.35)
            or not 0 <= action[6] <= 1
            or np.any(
                (action[:6] < self.model.jnt_range[:6, 0])
                | (action[:6] > self.model.jnt_range[:6, 1])
            )
        ):
            raise ValueError("out of range command")
        self.data.ctrl[:] = np.r_[action[:6], action[6] * 255.0]

    def step(self, action):
        self.set_command(action)
        mj.mj_step(self.model, self.data, nstep=self.substeps)
        mj.mj_forward(self.model, self.data)


def expert(arm):
    """Collision clearance waypoints, quintic interpolation, then IK at control rate."""
    a, b = arm.start.copy(), arm.goal.copy()
    a[2] = b[2] = arm.task.pinch_height
    above_a, above_b = a + [0, 0, 0.12], b + [0, 0, 0.12]
    # Unload the pads after contact to reduce rebound when opening in zero gravity.
    release = b.copy()
    if arm.gravity == "zero":
        release[2] += 0.0012 if arm.name == "satellite_join" else 0.0002
    stages = [
        ("approach", above_a, 0.0, 10),
        ("descend", a, 0.0, 9),
        ("settle", a, 0.0, 3),
        ("grasp", a, 0.83, 6),
        ("lift", above_a, 0.83, 10),
        ("transfer", above_b, 0.83, 16),
        ("align", above_b, 0.83, 2),
        ("insert", b, 0.83, 11),
        ("seat", release, 0.83, 3),
        ("release", release, 0.0, 6),
        ("retreat", above_b, 0.0, 9),
        ("verify", above_b, 0.0, 4),
    ]
    old, grip, q = HOME, 0.0, arm.home
    for phase, new, width, steps in stages:
        for t in np.arange(1, steps + 1) / steps:
            u = t**3 * (10 + t * (6 * t - 15))
            target = old + u * (new - old)
            q = arm.ik(target, seed=q)
            yield phase, np.r_[q, grip + u * (width - grip)]
        old, grip = new, width
