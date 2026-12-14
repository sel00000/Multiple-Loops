"""A single calibrated head-height RGB stream for the two-socket insertion task.

Detection uses only the initial RGB frame, the camera calibration and the
four known material swatches.
The arm, hand and any resulting occlusions remain in the rendered scene.
"""

import atexit
from copy import copy
from hashlib import blake2b
from threading import local
from weakref import WeakKeyDictionary

import cv2
import mujoco as mj
import numpy as np

from .transfer_cases import DECK, EDGE, PALETTE

HEIGHT, WIDTH = 192, 256
HEAD = np.array([0.15, 0.0, 1.24])
LOOKAT = np.array([0.60, 0.0, 0.123])
FORWARD = (LOOKAT - HEAD) / np.linalg.norm(LOOKAT - HEAD)
RIGHT = np.array([0.0, -1.0, 0.0])
UP = np.cross(RIGHT, FORWARD)
FOVY = 41.82812169855287  # 54 degrees horizontally to include both hands
FOCAL = HEIGHT / (2 * np.tan(np.deg2rad(FOVY / 2)))
SOCKET_RGBA = {"R": "1 .60 .44 1", "B": ".30 .89 1 1"}
OUTER, RAIL_HEIGHT = 0.100, 0.018
_DECK = np.array([0.16, 0.235, 0.315])
_COLORS = np.array(
    [np.frombuffer(bytes.fromhex(PALETTE[k]), np.uint8) / 255 for k in "RB"]
    + [np.fromstring(SOCKET_RGBA[k], sep=" ")[:3] for k in "RB"]
)
_SS = 2


def _assets(m):
    """The GL context holds mesh and texture buffers, never the live episode state."""
    key = blake2b(digest_size=16)
    for name in (
        "mesh_vert",
        "mesh_normal",
        "mesh_face",
        "mesh_texcoord",
        "mesh_vertnum",
        "mesh_facenum",
        "tex_data",
        "hfield_data",
    ):
        key.update(getattr(m, name).tobytes())
    return key.digest()


class _Camera:
    def __init__(self, model):
        w, h = WIDTH * _SS, HEIGHT * _SS
        scene_model = copy(model)
        scene_model.vis.global_.offwidth = w
        scene_model.vis.global_.offheight = h
        scene_model.vis.quality.offsamples = 4
        scene_model.vis.quality.shadowsize = 64
        self.gl = mj.GLContext(w, h)
        self.gl.make_current()
        self.ctx = mj.MjrContext(scene_model, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.scene = mj.MjvScene(model, maxgeom=2000)
        self.view = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, self.view)
        self.options = mj.MjvOption()
        self.rect = mj.MjrRect(0, 0, w, h)
        self.pixels = np.empty((h, w, 3), np.uint8)

    def close(self):
        self.gl.make_current()
        self.ctx.free()
        self.gl.free()

    def render(self, m, d, exposure):
        self.gl.make_current()
        scene = self.scene
        mj.mjv_updateScene(
            m, d, self.options, None, self.view, mj.mjtCatBit.mjCAT_ALL, scene
        )
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        scene.nlight = 1
        lamp = scene.lights[0]
        lamp.ambient[:] = exposure
        lamp.diffuse[:] = 0
        lamp.specular[:] = 0
        for cam in scene.camera:
            cam.pos[:] = HEAD
            cam.forward[:] = FORWARD
            cam.up[:] = UP
            cam.orthographic = False
            cam.frustum_top = 0.02 * HEIGHT * 0.5 / FOCAL
            cam.frustum_bottom = -cam.frustum_top
            cam.frustum_width = 0
            cam.frustum_near, cam.frustum_far = 0.02, 3.0
        mj.mjr_render(self.rect, scene, self.ctx)
        mj.mjr_readPixels(self.pixels, None, self.rect, self.ctx)
        # Area integration preserves coverage at sub-pixel edges. Each call
        # returns a fresh array so the subsequent frame cannot modify a log.
        small = cv2.resize(self.pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        return small[::-1].copy()


class _Buffers(local):
    def __init__(self):
        self.keys = WeakKeyDictionary()
        self.current = self.camera = None
        self.registered = False

    def acquire(self, model):
        if model not in self.keys:
            self.keys[model] = _assets(model)
        key = self.keys[model]
        if self.current != key:
            if self.camera is not None:
                self.camera.close()
                self.current = self.camera = None
            self.camera = _Camera(model)
            self.current = key
            if not self.registered:
                # EGL must initialize before its release callback is registered.
                atexit.register(self.close)
                self.registered = True
        return self.camera

    def close(self):
        if self.camera is not None:
            self.camera.close()
            self.current = self.camera = None
        self.keys.clear()


_buffers = _Buffers()


def render(rig, *, exposure=1.0):
    """Return independent uint8 RGB [192, 256, 3] without advancing the clock."""
    if not 0.7 <= exposure <= 1.0:
        raise ValueError("exposure must be in [0.7, 1.0]")
    return _buffers.acquire(rig.model).render(rig.model, rig.data, exposure)


def close():
    """Release this thread's reusable camera. Safe between episodes."""
    _buffers.close()


def _edges(profiles):
    """Integrate the anti-aliased outer edges along the last dimension."""
    mask = profiles >= 0.5
    left = np.argmax(mask, axis=1)
    right = profiles.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    if (left < 1).any() or (right >= profiles.shape[1] - 1).any():
        raise ValueError("missing edge")
    rows = np.arange(len(profiles))
    a = left + 1 - profiles[rows, left - 1] - profiles[rows, left]
    b = right + profiles[rows, right] + profiles[rows, right + 1]
    return np.column_stack((a, b))


def _locate(rgb, colour, background, socket):
    # Locate a full-colour interior, then recover fractional edge coverage
    # by projection onto the measured deck-to-paint colour vector.
    x, y, w, h = cv2.boundingRect(cv2.inRange(rgb, colour - 9, colour + 9))
    if not 12 <= min(w, h) <= max(w, h) <= 32:
        raise ValueError("missing or ambiguous object")
    if x < 3 or y < 3 or x + w + 3 > WIDTH or y + h + 3 > HEIGHT:
        raise ValueError("cropped object")
    crop = rgb[y - 3 : y + h + 3, x - 3 : x + w + 3].astype(float)
    direction = colour - background
    weight = np.clip((crop - background) @ direction / (direction @ direction), 0, 1)
    width = OUTER if socket else EDGE
    top = DECK + (RAIL_HEIGHT if socket else EDGE)
    c, s = -FORWARD[2], FORWARD[0]
    # The far top and near bottom edges are horizontal in this calibrated
    # view. Intersect each pixel ray with its own support plane.
    strip = weight[:, 3 + w // 4 : 3 + w - w // 4].T
    v = _edges(strip).mean(axis=0) + y - 3
    slope = (HEIGHT / 2 - v) / FOCAL
    dx = (HEAD[2] - np.array([top, DECK])) * (s + c * slope) / (c - s * slope)
    # At any intermediate row the outer edge farther from the optical axis
    # is on the top plane and the opposite edge is on the bottom plane.
    first, last = 3 + h // 3, 3 + h - h // 3
    interior = crop[first:last, 3 + w // 3 : 3 + w - w // 3]
    if np.max(abs(interior - (background if socket else colour))) > 10:
        raise ValueError("occluded cube or occupied socket")
    u = _edges(weight[first:last]) + x - 3
    levels = np.array([top, DECK]) if u.mean() < WIDTH / 2 else np.array([DECK, top])
    slope = (HEIGHT / 2 - (y - 3 + np.arange(first, last) + 0.5)) / FOCAL
    depth = (HEAD[2] - levels) / (c - s * slope[:, None])
    dy = (WIDTH / 2 - u) * depth / FOCAL
    if max(abs(dx[0] - dx[1] - width), abs(dy[:, 0] - dy[:, 1] - width).max()) > 0.002:
        raise ValueError("occluded object or damaged socket")
    return HEAD[:2] + [dx.mean(), dy.mean()]


def detect(rgb):
    """Decode unobstructed red, blue, red socket, blue socket XY in metres."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.shape != (HEIGHT, WIDTH, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected uint8 RGB [192, 256, 3]")
    background = np.median(rgb.reshape(-1, 3), axis=0)
    gain = (_DECK @ background) / (_DECK @ _DECK)
    if not 175 <= gain <= 258 or np.max(abs(_DECK * gain - background)) > 2:
        raise ValueError("invalid deck illumination")
    return np.array(
        [
            _locate(rgb, gain * colour, background, i >= 2)
            for i, colour in enumerate(_COLORS)
        ]
    )
