"""Estimate handle and receiver poses from calibrated top-down RGB-D only."""

import numpy as np

from .scene import DECK


def _face(u, v, scale, size, partial=False):
    # Discard isolated side-wall samples at the requested depth. The outer
    # edge away from the central robot link remains visible on each row.
    cols = np.flatnonzero(np.bincount(u) >= 4)
    rows = np.flatnonzero(np.bincount(v) >= 4)
    if not len(cols) or not len(rows):
        return None
    lo = np.array([cols[0], rows[0]])
    hi = np.array([cols[-1], rows[-1]]) + 1
    diff = (hi - lo) * scale - size
    if abs(diff[0]) > 0.002 or diff[1] > 0.002:
        return None
    center = (hi + lo) / 2
    if diff[1] < -0.002:
        if not partial or diff[1] < -0.5 * size[1]:
            return None
        center[1] = lo[1] + size[1] / (2 * scale)
    return center


def measure(rgb, depth, eye, fovy, catalog):
    """Match measured heights and silhouettes against the handling fixture catalog."""
    height, width = depth.shape
    f = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    z = eye[2] - depth
    r, g, b = rgb.transpose(2, 0, 1)
    metal = (r >= g) & (g > b) & (r > 100)
    v, u = np.where(metal)
    levels = z[v, u]

    def world(px, scale):
        return eye[:2] + (px - [width / 2, height / 2]) * [scale, -scale]

    out = {}
    for key, spec in catalog.items():
        top = DECK + spec.base + 0.05
        handle = np.abs(levels - top) < 0.00025
        if handle.sum() < 100:
            continue
        lift = float(np.median(levels[handle]))
        scale = (eye[2] - lift) / f
        point = _face(u[handle], v[handle], scale, (0.034, 0.032))
        if point is None:
            continue
        source = world(point, scale)
        rim = DECK + spec.rim
        mask = np.abs(levels - rim) < 0.00015
        scale = (eye[2] - rim) / f
        size = (2 * (spec.x + spec.gap + 0.008), 2 * (spec.y + spec.gap + 0.008))
        point = _face(u[mask], v[mask], scale, size, partial=True)
        if point is None:
            continue
        goal = world(point, scale)
        offset = np.zeros(2)
        if key == "sensor_insert":
            # Measure the shoulder of the sensor housing separately from its grip.
            yy, xx = np.where(np.abs(z - (lift - 0.05)) < 0.0003)
            scale = (eye[2] - lift + 0.05) / f
            local = np.linalg.norm(world(np.c_[xx, yy], scale) - source, axis=1) < 0.055
            point = _face(xx[local], yy[local], scale, (2 * spec.x, 2 * spec.y))
            if point is None:
                continue
            offset = source - world(point, scale)
        out[key] = {
            "source": np.r_[source, lift - 0.031],
            "goal": np.r_[goal, spec.pinch_height],
            "offset": offset,
            "done": bool(np.linalg.norm(source - offset - goal) <= spec.xy_tol),
        }
    return out
