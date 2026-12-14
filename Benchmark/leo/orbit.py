"""Circular equatorial reference orbit and a rigid workcell fixed to its RTN frame."""

import mujoco as mj
import numpy as np

from assembly.control import Arm

EARTH_KM = 6371.0084
ALTITUDE_KM = 400.0
RADIUS_KM = EARTH_KM + ALTITUDE_KM
MEAN_MOTION = (398600.435507 / RADIUS_KM**3) ** 0.5
EARTH_SPIN = 7.292115e-5
# The bench is tilted with respect to nadir. Columns map radial, along-track
# and orbit-normal components into MuJoCo's workcell axes.
_radial = np.array([-0.48, -0.535, 0.696])
_radial /= np.linalg.norm(_radial)
_tangent = np.cross([0, 0, 1], _radial)
_tangent /= np.linalg.norm(_tangent)
RTN = np.column_stack((_radial, _tangent, np.cross(_radial, _tangent)))
FORCE_DT = 0.01


def acceleration(position, velocity):
    """Linear Hill–Clohessy–Wiltshire acceleration of a nearby COM, in m/s²."""
    x, _, z = position @ RTN
    vx, vy, _ = velocity @ RTN
    n = MEAN_MOTION
    return RTN @ [3 * n**2 * x + 2 * n * vy, -2 * n * vx, -(n**2) * z]


class OrbitalArm(Arm):
    """The fixed base follows the reference orbit. Only the payload flies freely."""

    def __init__(self, task):
        super().__init__(task, gravity="zero")
        m = self.model
        # Exclude the legacy small globe from both cameras, including depth.
        m.geom("earth_reference").group[0] = 5
        self.payload = m.body("payload").id
        self.bodies = np.flatnonzero((m.body_rootid == self.payload) & (m.body_mass > 0))
        self.masses = m.body_mass[self.bodies, None]
        self.block = round(FORCE_DT / m.opt.timestep)
        if self.substeps % self.block or not np.isclose(self.block * m.opt.timestep, FORCE_DT):
            raise ValueError("incompatible substep interval")

    def start_row(self, row):
        draw = row["variations"]
        self.reset(draw["split"], draw["index"])
        if not np.array_equal(self.data.mocap_pos, np.reshape(draw["decks_m"], (2, 3))):
            raise ValueError("reset positions differ from frozen decks")
        self.data.joint("payload_free").qvel[:3] = draw["velocity_m_s"]
        self.phase = np.deg2rad(draw["phase_deg"])
        mj.mj_forward(self.model, self.data)

    def advance(self, steps):
        """Hold the small orbital perturbation over each 10 ms of contact dynamics."""
        if steps % self.block:
            raise ValueError("advance must use whole orbital force intervals")
        m, d, p = self.model, self.data, self.payload
        for _ in range(steps // self.block):
            mj.mj_subtreeVel(m, d)
            a = acceleration(d.subtree_com[p], d.subtree_linvel[p])
            # Distribute force by mass over welded children. No spurious COM torque.
            d.xfrc_applied[self.bodies, :3] = self.masses * a
            mj.mj_step(m, d, nstep=self.block)
            mj.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError("invalid MuJoCo state")

    def step(self, action):
        self.set_command(action)
        self.advance(self.substeps)
