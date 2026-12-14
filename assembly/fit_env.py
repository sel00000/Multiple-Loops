"""Paired square insertion, Earth gravity. Only contact and friction hold the parts."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .cube_rebuild import add, block
from .earth_dual import PREFIX
from .scene import ROOT, vec
from .transfer_cases import DECK, EDGE
from .vision_grip import KEYS, PINCH
from .vision_rig import Bench, arm_geoms, init_hands, make_bench, ready_hands

CENTER = np.array([[0.48, -0.18], [0.48, 0.18], [0.71, -0.165], [0.71, 0.165]])
SPAN = 0.035
INNER = 0.084
HEIGHT = 0.018
OUTER = 0.100
PERIOD = 0.04
SUBSTEPS = 20
COLORS = {"R": "1 .60 .44 1", "B": ".30 .89 1 1"}
FOLDER = ROOT / "runs/fit"
OUT = ROOT / "results/fit"


def layout(seed):
    return CENTER + np.random.default_rng(seed).uniform(-SPAN, SPAN, CENTER.shape)


def xml(coupler_margin=0.0):
    root = make_bench(PINCH)
    root.set("model", "A0912_V_2F85_dual_square_insert")
    world = root.find("worldbody")
    from .fit_camera import FOVY, HEAD, RIGHT, UP

    # A named view on the fixed pole. It adds no mass, collision mesh or head shell.
    add(
        world.find("body[@name='rig']"),
        "camera",
        name="head_rgb",
        pos=vec(HEAD),
        xyaxes=vec(np.r_[RIGHT, UP]),
        fovy=str(FOVY),
    )
    center = (INNER + OUTER) / 4
    width = (OUTER - INNER) / 4
    for k, point in zip(KEYS, CENTER[2:], strict=True):
        fixture = add(
            world, "body", name="socket_" + k, mocap="true", pos=vec([*point, DECK])
        )
        for sign in (-1, 1):
            for j, (x, y, hx, hy) in enumerate(
                (
                    (sign * center, 0, width, OUTER / 2),
                    (0, sign * center, INNER / 2, width),
                )
            ):
                block(
                    fixture,
                    [x, y, HEIGHT / 2],
                    [hx, hy, HEIGHT / 2],
                    COLORS[k],
                    name=f"rail_{k}_{j}_{sign}",
                    friction=".48 .001 .0001",
                    solref=".006 1",
                )
    if not np.isfinite(coupler_margin) or not 0 <= coupler_margin <= .005:
        raise ValueError("invalid coupler margin in radians")
    if coupler_margin:
        # Activate the solver before the original bound. Keep the vendor joint range.
        joint = root.find(".//default[@class='coupler']/joint")
        joint.set("margin", str(coupler_margin))
    return root


@lru_cache
def _model(coupler_margin=0.0):
    root = xml(coupler_margin)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    home = ET.parse(ROOT / "models/a0912_v.xml").find("keyframe/key[@name='ready']")
    q = np.fromstring(home.attrib["ctrl"], sep=" ")[:12].reshape(2, 6)
    if (
        m.neq != 6
        or np.any(m.eq_type == mj.mjtEq.mjEQ_WELD)
        or m.nu != 14
        or m.nmocap != 2
    ):
        raise ValueError("unexpected mechanism or payload constraint")
    if not np.isclose(SUBSTEPS * m.opt.timestep, PERIOD):
        raise ValueError("invalid control period")
    return m, q


class InsertionBench(Bench):
    def __init__(self, seed=0, *, coupler_margin=0.0):
        self.seed = seed
        self.layout = layout(seed)
        self.model, home = _model(coupler_margin)
        m = self.model
        self.data = d = mj.MjData(m)
        self.scratch = mj.MjData(m)
        self.drives = np.array(
            [[m.actuator(p + f"joint_{j}").id for j in range(1, 7)] for p in PREFIX]
        )
        self.joints = np.array(
            [[m.joint(p + f"joint_{j}").id for j in range(1, 7)] for p in PREFIX]
        )
        self.qids = m.jnt_qposadr[self.joints]
        self.dofs = m.jnt_dofadr[self.joints]
        self.driver_ids = np.array(
            [
                [m.joint(p + s + "_driver_joint").qposadr[0] for s in ("left", "right")]
                for p in PREFIX
            ]
        )
        self.heads = np.array([m.body(p + "head").id for p in PREFIX])
        self.blocks = {k: m.geom("solid_" + k).id for k in KEYS}
        self.bids = {k: m.body("cube_" + k).id for k in KEYS}
        self.part_ids = np.array(list(self.bids.values()))
        self.surface = m.geom("surface").id
        self.park = np.array([[0.6, -0.394, 0.386], [0.6, 0.394, 0.386]])
        self.armgeom = arm_geoms(m)
        self.mode = "ready"
        init_hands(self)
        ready_hands(self, 0)
        d.qpos[self.qids] = d.ctrl[self.drives] = home
        for i, k in enumerate(KEYS):
            d.joint("free_" + k).qpos[:3] = [*self.layout[i], DECK + EDGE / 2]
            d.mocap_pos[m.body("socket_" + k).mocapid[0], :2] = self.layout[2 + i]
        mj.mj_forward(m, d)
        mj.mj_step(m, d, nstep=120)
        mj.mj_forward(m, d)
        d.time = 0
        self.start = d.xpos[self.part_ids].copy()

    def state(self):
        q = self.data.qpos
        return (
            np.c_[q[self.qids], np.clip(q[self.driver_ids].mean(1) / 0.8, 0, 1)]
            .astype(np.float32)
            .reshape(-1)
        )

    def command(self):
        d = self.data
        return np.c_[d.ctrl[self.drives], d.ctrl[self.grippers] / 255].reshape(-1)

    def step(self, action):
        action = np.asarray(action, dtype=float).reshape(2, 7)
        d, m = self.data, self.model
        limits = m.actuator_ctrlrange[self.drives]
        if (
            not np.all(np.isfinite(action))
            or np.any(action[:, :6] < limits[:, :, 0])
            or np.any(action[:, :6] > limits[:, :, 1])
            or np.any(action[:, 6] < 0)
            or np.any(action[:, 6] > 1)
        ):
            raise ValueError("action limits")
        start = d.ctrl.copy()
        end = start.copy()
        end[self.drives] = action[:, :6]
        end[self.grippers] = action[:, 6] * 255.0
        slope = (end - start) / SUBSTEPS
        for j in range(1, SUBSTEPS + 1):
            d.ctrl[:] = start + j * slope
            mj.mj_step(m, d)
            if not d.ncon:
                continue
            pairs = d.contact.geom
            arm = self.armgeom[pairs]
            for idx in np.flatnonzero(arm[:, 0] != arm[:, 1]):
                a, b = pairs[idx]
                if self.armgeom[a] < 0:
                    a, b = b, a
                i = self.armgeom[a]
                if a not in self.pads[i] or b != self.blocks[KEYS[i]]:
                    raise Collision(
                        m.geom(int(a)).name or m.body(m.geom_bodyid[a]).name,
                        m.geom(int(b)).name or m.body(m.geom_bodyid[b]).name,
                    )
        mj.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("integration failure")


class Collision(Exception):
    pass


# Same time axis in every demonstration. Only the Cartesian expert uses IK.
# The evaluation path consumes the learned 14-D actuator commands directly.
PHASES = (
    ("approach", 94),
    ("descend", 35),
    ("close", 20),
    ("lift", 34),
    ("carry", 94),
    ("insert", 36),
    ("open", 20),
    ("withdraw", 34),
    ("return", 56),
    ("verify", 26),
)
STEPS = sum(n for p, n in PHASES)
CLOSE = 34 / 255
LABELS = np.repeat([p for p, n in PHASES], [n for p, n in PHASES])


def expert(b):
    current = b.park.copy()
    ctrl = b.command().reshape(2, 7)

    def above(points, z):
        return np.c_[points, np.full(2, z)]

    pick, dest = b.layout[:2], b.layout[2:]
    path = (
        above(pick, 0.263),
        above(pick, 0.127),
        above(pick, 0.127),
        above(pick, 0.26),
        above(dest, 0.26),
        above(dest, 0.129),
        above(dest, 0.129),
        above(dest, 0.26),
        b.park,
        b.park,
    )
    program = []
    for (phase, n), end in zip(PHASES, path, strict=True):
        closing = ctrl[:, 6].copy()
        target = CLOSE if phase in {"close", "lift", "carry", "insert"} else 0.0
        approach = n - (9 if phase in {"close", "open"} else 5)
        for t in np.minimum(1.0, np.arange(1, n + 1) / approach):
            progress = t**3 * (10 + t * (-15 + 6 * t))
            if phase not in {"close", "open", "verify"}:
                xyz = current + (end - current) * progress
                for side in (0, 1):
                    ctrl[side, :6] = b.solve(side, np.r_[xyz[side], 0], ctrl[side, :6])
            ctrl[:, 6] = closing + (target - closing) * progress
            program.append(ctrl.ravel().copy())
        current = end
    return np.array(program, dtype=np.float32)
