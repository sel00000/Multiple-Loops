"""Persistent Earth-gravity A0912 workcell. Only the scorer reads object state."""

import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .control import HOME, Arm
from .episodes import Score
from .scene import DECK, DT, GOLD, TASKS, Task, box, compose, vec
from .scene import layout as standard_layout

PARTS = {
    **TASKS,
    # The original block's painted square becomes a shallow physical tray.
    "pick_place": replace(TASKS["pick_place"], rim=0.003, gap=0.015),
    "sensor_insert": Task("센서를 장착해 줘", 0.030, 0.023, 0.048, 0.021, 0.003, 0.003, 4),
}

HEIGHT, WIDTH = 768, 1024
EYE = (0.6, 0, 2.5)
FOV = 16.0


def _positions(parts, split, index, layout):
    if layout is not None:
        pair = np.array(layout, dtype=float)
        if (
            len(parts) != 1
            or pair.shape != (2, 3)
            or not np.isfinite(pair).all()
            or not np.allclose(pair[:, 2], DECK)
        ):
            raise ValueError("single layout requires two XYZ deck positions")
        return {parts[0]: pair}
    pair = standard_layout(split, index)
    if len(parts) == 1:
        return {parts[0]: pair}
    rng = np.random.default_rng([119, ("train", "val", "test").index(split), index])
    result = {}
    for i, key in enumerate(rng.permutation(sorted(parts))):
        xy = standard_layout(split, (index + i * 23771) % 100000)
        xy[:, 0] = 0.60 + 0.21 * (i - (len(parts) - 1) / 2) + (xy[:, 0] - 0.60) / 4
        result[str(key)] = xy
    return result


def _build(positions, handle_x):
    # Reuse the original physical assets, including the heavy satellite pad settings.
    base = compose("satellite_join" if "satellite_join" in positions else "pick_place")
    world = base.find("worldbody")
    for name in ("A", "B", "payload"):
        world.remove(world.find(f"body[@name='{name}']"))
    ET.SubElement(base.find("visual"), "global", offheight=str(HEIGHT), offwidth=str(WIDTH))
    world.find("camera").attrib.update(pos=vec(EYE), xyaxes="1 0 0 0 1 0", fovy=str(FOV))
    assets = base.find("asset")
    for key, (start, goal) in positions.items():
        spec = PARTS[key]
        src = compose(key if key in TASKS else "pick_place")
        for mesh in src.findall("./asset/mesh"):
            name = mesh.get("name")
            if name and assets.find(f"mesh[@name='{name}']") is None:
                assets.append(mesh)
        for name, xyz in [("A", start), ("B", goal), ("payload", start)]:
            body = src.find(f"./worldbody/body[@name='{name}']")
            body.set("pos", vec(xyz))
            if name != "payload":
                # Delete every decorative deck geom, retaining only solid fixtures.
                for geom in body.findall("geom[@contype='0']"):
                    body.remove(geom)
                if name == "B" and key in ("sensor_insert", "pick_place"):
                    x, y, h = spec.x + spec.gap, spec.y + spec.gap, spec.rim
                    for sign in (-1, 1):
                        box(
                            body,
                            (sign * (x + 0.004), 0, h / 2),
                            (0.004, y + 0.008, h / 2),
                            GOLD,
                        )
                        box(
                            body,
                            (0, sign * (y + 0.004), h / 2),
                            (x, 0.004, h / 2),
                            GOLD,
                        )
            elif key == "sensor_insert":
                body.find("geom").attrib.update(
                    pos=vec((0, 0, spec.base / 2)),
                    size=vec((spec.x, spec.y, spec.base / 2)),
                )
                body.find("geom[@name='handle']").set("pos", vec((handle_x, 0, spec.base + 0.025)))
            for node in body.iter():
                if node.get("name"):
                    node.set("name", f"{key}_{node.get('name')}")
            world.append(body)
    return mj.MjModel.from_xml_string(ET.tostring(base, encoding="unicode"))


class _CellArm(Arm):
    def __init__(self, positions, handle_x):
        self.gravity = "earth"
        self.model = m = _build(positions, handle_x)
        self.data, self.scratch = mj.MjData(m), mj.MjData(m)
        d = self.data
        self.site = m.site("pinch").id
        self.substeps = round(DT / m.opt.timestep)
        self.home = self.ik(HOME, seed=[0, 0.35, 1.6, 0, 1.2, 1.57])
        d.qpos[:6] = d.ctrl[:6] = self.home
        mj.mj_step(m, d, nstep=2 * self.substeps)
        mj.mj_forward(m, d)


class _LocalNames:
    """Present the original Score with one object's names in a shared simulation."""

    def __init__(self, obj, key):
        self.obj, self.key = obj, key

    def __getattr__(self, name):
        return getattr(self.obj, name)

    def body(self, name):
        return self.obj.body(self.key + "_" + name if name in ("payload", "B") else name)

    def joint(self, name):
        return self.obj.joint(self.key + "_" + name)

    def geom(self, name):
        return self.obj.geom(self.key + "_" + name)


class Workcell:
    def __init__(
        self, parts: tuple[str, ...], split: str, index: int, *, layout=None, handle_x=0.009
    ):
        if not 1 <= len(parts) <= 3 or len(set(parts)) != len(parts) or set(parts) - PARTS.keys():
            raise ValueError("expected one to three distinct known parts")
        if not -0.012 <= handle_x <= 0.012:
            raise ValueError("invalid handle mounting point")
        self.arm = _CellArm(_positions(parts, split, index, layout), handle_x)
        self._renderer = None
        self._scores = {}
        self._completed = {}
        self._active = None

    def observe(self):
        from .cell_vision import measure

        if self._renderer is None:
            self._renderer = mj.Renderer(self.arm.model, height=HEIGHT, width=WIDTH)
        opt = mj.MjvOption()
        opt.geomgroup[:] = [1, 0, 0, 0, 1, 0]  # Same link silhouettes as sensors.Camera
        opt.sitegroup[:] = 0
        r = self._renderer
        r.update_scene(self.arm.data, camera="overhead", scene_option=opt)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        return rgb, measure(rgb, depth, EYE, FOV, PARTS)

    def begin(self, key):
        for prev, (score, _) in self._scores.items():
            self._completed.setdefault(prev, len(score.trace))
        arm = self.arm
        view = SimpleNamespace(
            model=_LocalNames(arm.model, key),
            data=_LocalNames(arm.data, key),
            gravity=arm.gravity,
            task=PARTS[key],
        )
        view.goal = view.data.body("B").xpos
        self._scores[key] = (Score(view), view)
        self._active = key

    def step(self, action):
        self.arm.step(action)
        for score, view in self._scores.values():
            view.tcp, view.state = self.arm.tcp, self.arm.state
            score.update(view)

    def results(self):
        results = {}
        for key, (score, view) in self._scores.items():
            r = score.result() if score.trace else {"success": False, "reason": "no_motion"}
            # End-effector clearance and gripper opening apply to the active
            # manipulation. Prior parts must stay seated during every later tick.
            if key in self._completed:
                tail = score.trace[self._completed[key] :]
                r["retained_ticks"] = len(tail)
                if any(
                    x[7] > view.task.xy_tol or abs(x[8]) >= 0.0015 or x[9] > view.task.angle_deg
                    for x in tail
                ):
                    r.update(success=False, reason="previous_placement_lost")
            results[key] = r
        return results

    def result(self):
        return self.results()[self._active]

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
