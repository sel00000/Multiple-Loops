"""Calibrated multi-view RGB-D sensing of the tabletop.

A reference scene and the live scene each emit the same Frame format. The
recognizer accepts pixels and camera extrinsics only. It uses the known cube
size and calibrated deck height, button lattice, and colour chart. No
segmentation IDs, task code, object list, or simulation poses enter estimation.
"""

import atexit
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from threading import local
from weakref import WeakKeyDictionary
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import vec
from .transfer_cases import DECK, EDGE, PALETTE, world
from .transfer_rig import LIT, button, rgba

WIDTH, HEIGHT = 360, 320
PIXEL = 0.003
VIEWS = ((135, -45), (225, -45), (315, -45), (45, -45))
HALF = EDGE * 0.5


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    origin: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    scale: float = PIXEL

    def xyz(self, y, x):
        h, w = self.depth.shape
        return (
            self.origin
            + np.outer(self.depth[y, x], self.forward)
            + np.outer((x + 0.5 - w / 2) * self.scale, np.cross(self.forward, self.up))
            + np.outer((h / 2 - y - 0.5) * self.scale, self.up)
        )


class _RGBD:
    """Read visible RGB and metric depth from the same MuJoCo render pass."""

    def __init__(self, model):
        visual = copy(model)
        visual.vis.global_.offwidth = WIDTH
        visual.vis.global_.offheight = HEIGHT
        visual.vis.quality.offsamples = 0
        visual.vis.quality.shadowsize = 128
        self.gl = mj.GLContext(WIDTH, HEIGHT)
        self.gl.make_current()
        self.ctx = mj.MjrContext(visual, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.ctx.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scene = mj.MjvScene(model, maxgeom=2000)
        self.rect = mj.MjrRect(0, 0, WIDTH, HEIGHT)
        self.opt = mj.MjvOption()
        self.cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, self.cam)
        self.cam.distance = 1.6
        self.cam.lookat[:] = (0.60, 0, 0.200)

    def close(self):
        if hasattr(self, "ctx"):
            self.gl.make_current()
            self.ctx.free()
            self.gl.free()
            del self.ctx

    def frames(self, m, d):
        self.gl.make_current()
        sc = self.scene
        for az, el in VIEWS:
            self.cam.azimuth = az
            self.cam.elevation = el
            mj.mjv_updateScene(
                m, d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, sc
            )
            # Uniform illumination emulates a calibrated colour inspection cell.
            # Geometry, the arms, and the resulting occlusion are left intact.
            sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            sc.nlight = 1
            sc.lights[0].ambient[:] = 1
            sc.lights[0].diffuse[:] = 0
            sc.lights[0].specular[:] = 0
            origin = np.mean([c.pos for c in sc.camera], axis=0, dtype=float)
            for cam in sc.camera:
                cam.orthographic = True
                cam.frustum_top = HEIGHT * PIXEL / 2
                cam.frustum_bottom = -cam.frustum_top
                cam.frustum_width = 0
                cam.frustum_near = 0.02
                cam.frustum_far = 3.2
                cam.pos[:] = origin
            rgb = np.empty((HEIGHT, WIDTH, 3), np.uint8)
            depth = np.empty((HEIGHT, WIDTH), np.float32)
            mj.mjr_render(self.rect, sc, self.ctx)
            mj.mjr_readPixels(rgb, depth, self.rect, self.ctx)
            z = cam.frustum_far - depth[::-1] * (cam.frustum_far - cam.frustum_near)
            yield Frame(
                rgb[::-1].copy(),
                z,
                origin,
                cam.forward.astype(float),
                cam.up.astype(float),
            )


class _Buffers(local):
    """Reuse one GL asset set per distinct model, without retaining live MjData."""

    def __init__(self):
        self.keys = WeakKeyDictionary()
        self.renderers = {}

    def renderer(self, model):
        if model not in self.keys:
            h = blake2b(digest_size=20)
            for attr in (
                "mesh_vert",
                "mesh_face",
                "mesh_normal",
                "mesh_texcoord",
                "mesh_vertnum",
                "mesh_facenum",
                "tex_data",
                "hfield_data",
            ):
                h.update(getattr(model, attr).tobytes())
            self.keys[model] = h.digest()
        key = self.keys[model]
        if key not in self.renderers:
            if len(self.renderers) >= 2:
                self.renderers.pop(next(iter(self.renderers))).close()
            self.renderers[key] = _RGBD(model)
            # EGL must be initialized before registering its release callback.
            if len(self.renderers) == 1:
                atexit.register(self.close)
        return self.renderers[key]

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.renderers.clear()
        self.keys.clear()


_buffers = _Buffers()


def close_cameras():
    _buffers.close()


def capture(rig):
    """Observe the live rig without changing its render options or simulation."""
    return tuple(_buffers.renderer(rig.model).frames(rig.model, rig.data))


def goal_frames(case):
    """Render an independent, arm-free fixture showing the requested arrangement."""
    xml = ET.Element("mujoco")
    body = ET.SubElement(xml, "worldbody")
    ET.SubElement(
        body,
        "geom",
        type="box",
        size=".397 .52 .012",
        pos=vec([0.60, 0, DECK - 0.012]),
        rgba=".16 .235 .315 1",
    )
    if "bits" in case.goal:
        for i, b in enumerate(case.goal["bits"]):
            p = button(i)
            ET.SubElement(
                body,
                "geom",
                type="box",
                size=".046 .046 .011",
                pos=vec(p - [0, 0, 0.046]),
                rgba=".73 .79 .83 1",
            )
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                size=".016 .005",
                pos=vec(p - [0, 0, 0.005]),
                rgba=LIT[b],
            )
    else:
        for k, slot in case.goal.items():
            ET.SubElement(
                body,
                "geom",
                type="box",
                size=vec([HALF] * 3),
                pos=vec(world(slot)),
                rgba=rgba(k),
            )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return tuple(_buffers.renderer(model).frames(model, data))


def save_frames(path, frames):
    """Save raw calibration and RGB-D measurements for offline re-estimation."""
    np.savez_compressed(
        path,
        **{k: np.stack([getattr(f, k) for f in frames]) for k in Frame.__annotations__},
    )


def load_frames(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            Frame(*row)
            for row in zip(*(data[k] for k in Frame.__annotations__), strict=True)
        )


@lru_cache(maxsize=1)
def _chart():
    # 6-bit channels keep the lookup table small. Adjacent bins tolerate
    # rounding and a few digital counts of colour noise.
    colors = [np.frombuffer(bytes.fromhex(c), np.uint8) for c in PALETTE.values()]
    colors.extend(
        np.rint(255 * np.fromstring(s, sep=" ")[:3]).astype(np.uint8) for s in LIT
    )
    chart = np.zeros((64, 64, 64), np.uint8)
    for index, rgb in enumerate(colors, 1):
        box = tuple(slice(max(0, int(c) - 1), int(c) + 2) for c in rgb >> 2)
        if chart[box].any():
            raise ValueError("ambiguous chart")
        chart[box] = index
    return chart


def _validate(frames):
    if len(frames) != len(VIEWS):
        raise ValueError("missing camera view")
    for frame, (az, el) in zip(frames, VIEWS, strict=True):
        if (
            frame.rgb.shape != (HEIGHT, WIDTH, 3)
            or frame.rgb.dtype != np.uint8
            or frame.depth.shape != (HEIGHT, WIDTH)
        ):
            raise ValueError("invalid RGB-D frame")
        if (
            not np.isfinite(frame.depth).all()
            or np.min(frame.depth) <= 0
            or np.max(frame.depth) > 3.201
            or np.ptp(frame.depth) < 0.001
        ):
            raise ValueError("invalid depth")
        # Check the recorded extrinsics against the calibrated camera array,
        # even when loading saved frames with unknown provenance.
        az, el = np.deg2rad([az, el])
        f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        u = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
        origin = np.array([0.60, 0, 0.20]) - 1.60 * f
        if any(
            np.shape(x) != (3,) or not np.allclose(x, w, rtol=0, atol=1e-6)
            for x, w in ((frame.origin, origin), (frame.forward, f), (frame.up, u))
        ) or not np.isclose(frame.scale, PIXEL, rtol=0, atol=1e-8):
            raise ValueError("unknown calibration")


def _point_groups(frames):
    groups = {}
    for frame in frames:
        rgb = frame.rgb
        labels = _chart()[tuple((rgb >> 2).transpose(2, 0, 1))]
        y, x = np.nonzero(labels)
        p = frame.xyz(y, x)
        roi = (
            (abs(p[:, 0] - 0.60) < 0.398)
            & (abs(p[:, 1]) < 0.510)
            & (p[:, 2] > DECK - 0.002)
            & (p[:, 2] < DECK + 4.1 * EDGE)
        )
        ids = labels[y, x][roi]
        points = p[roi]
        for label in np.unique(ids):
            groups.setdefault(int(label) - 1, []).append(points[ids == label])
    return {
        label: np.concatenate(parts)
        for label, parts in groups.items()
        if sum(map(len, parts)) >= 12
    }


def _buttons(groups):
    votes = np.zeros((24, 2), int)
    for bit in range(2):
        points = groups.get(len(PALETTE) + bit)
        if points is None:
            continue
        for i in range(24):
            d = points - button(i)
            votes[i, bit] = np.count_nonzero(
                (np.sum(d[:, :2] ** 2, axis=1) < 0.017**2) & (np.abs(d[:, 2]) < 0.015)
            )
    if np.any(np.max(votes, axis=1) < 5) or np.any(np.min(votes, axis=1) > 0):
        raise ValueError("button_occluded")
    return {"bits": np.argmax(votes, axis=1).tolist()}


def _center(x, cross):
    # Count an extreme as a face only if its samples span the transverse
    # dimension. A column of pixels on the adjoining wall is not a face.
    lo, hi = np.min(x), np.max(x)
    if hi - lo > EDGE + 0.015:
        raise ValueError("inconsistent cube extent")
    sides = []
    for mask, offset in ((x < lo + 0.0004, HALF), (x > hi - 0.0004, -HALF)):
        if np.count_nonzero(mask) >= 8 and np.ptp(cross[mask]) > 0.008:
            sides.append(np.median(x[mask]) + offset)
    if sides:
        return np.mean(sides)
    if hi - lo < EDGE - 0.005:
        raise ValueError("cube_occluded")
    return (lo + hi) / 2


def estimate(frames, expected=None):
    """Recover an arrangement, optionally checking inventory from a second image."""
    _validate(frames)
    groups = _point_groups(frames)
    if not groups:
        raise ValueError("no_targets")
    if any(k >= len(PALETTE) for k in groups):
        if any(k < len(PALETTE) for k in groups):
            raise ValueError("mixed cube and button evidence")
        out = _buttons(groups)
    else:
        out = {}
        tags = tuple(PALETTE)
        for i, pts in groups.items():
            x, y, z = pts.T
            level = int(np.floor((np.median(z) - DECK) / EDGE - 0.01))
            if len(pts) < 60 or level not in range(4):
                raise ValueError("cube_occluded")
            out[tags[i]] = np.array(
                [_center(x, y), _center(y, x), DECK + (level + 0.5) * EDGE]
            )
    if expected is not None and set(out) != set(expected):
        raise ValueError("unmatched inventory")
    return out


def observe(rig, expected=None):
    return estimate(capture(rig), expected)


def target(case):
    return estimate(goal_frames(case))


def orientation(frames, center):
    """Classify marked original +Z as up (1), horizontal (0) or down (-1)."""
    _validate(frames)
    if np.shape(center) != (3,) or not np.isfinite(center).all():
        raise ValueError("unknown marker location")
    votes = np.zeros(3, int)
    for f in frames:
        off = np.asarray(center) + [0, 0, HALF] - f.origin
        px = (
            f.depth.shape[1] / 2
            - 0.5
            + np.dot(off, np.cross(f.forward, f.up)) / f.scale
        )
        py = f.depth.shape[0] / 2 - 0.5 - np.dot(off, f.up) / f.scale
        y, x = np.mgrid[round(py) - 5 : round(py) + 6, round(px) - 5 : round(px) + 6]
        ok = (x >= 0) & (x < f.depth.shape[1]) & (y >= 0) & (y < f.depth.shape[0])
        x, y = x[ok], y[ok]
        delta = f.xyz(y, x) - center - [0, 0, HALF]
        hit = (np.linalg.norm(delta[:, :2], axis=1) < 0.006) & (
            abs(delta[:, 2]) < 0.002
        )
        color = f.rgb[y[hit], x[hit]]
        votes[0] += int(np.sum(np.max(color, axis=1) < 32))
        votes[1] += int(
            np.sum(
                np.all(
                    np.abs(color.astype(int) - list(bytes.fromhex(PALETTE["B"]))) < 8,
                    axis=1,
                )
            )
        )
        votes[2] += int(np.sum(np.min(color, axis=1) > 220))
    if np.max(votes) < 4:
        raise ValueError("mark_occluded")
    return int(np.argmax(votes) - 1)


def face(rig, center):
    return orientation(capture(rig), center)
