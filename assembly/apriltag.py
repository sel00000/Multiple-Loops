"""Metric tag36h11 measurements from a calibrated, rectified RGB or RGB-D frame.

Rendering, estimation and simulation scoring are separate. No object pose is
an input to estimate(). All lengths in metres and pixel centres at integers.
"""

from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np

SIZE = 0.056
FAMILY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
TABLE = {0: ("A", 0.131, 0.001), 1: ("B", 0.131, 0.001)}
PAIR = {
    2: ("cube_R", 0, 0.041),
    3: ("cube_B", 0, 0.041),
    4: ("socket_R", 0.095, 0.001),
    5: ("socket_B", 0.095, 0.001),
}


@dataclass
class Calibration:
    K: np.ndarray
    origin: np.ndarray
    axes: np.ndarray  # OpenCV to base
    height: int
    width: int

    @classmethod
    def from_camera(cls, rig, name, h, w):
        cam = rig.data.camera(name)
        fov = rig.model.camera(name).fovy[0]
        f = h / (2 * np.tan(np.deg2rad(fov) / 2))
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        return cls(K, cam.xpos.copy(), cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1]), h, w)


def draw_tags(scene, d, markers):
    """Render visual tags attached to their bodies, including moving blocks."""
    cell = SIZE / 8
    truth = {}
    for code, (body, x, z) in markers.items():
        b = d.body(body)
        rot = b.xmat.reshape(3, 3)
        centre = b.xpos + rot @ [x, 0, z]
        truth[code] = centre

        def tile(offset, width, white, centre=centre, rot=rot):
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError("tag scene capacity")
            g = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            color = 0.99 if white else 0.005
            mj.mjv_initGeom(
                g,
                mj.mjtGeom.mjGEOM_BOX,
                np.array([width / 2, width / 2, 0.00002]),
                centre + rot @ offset,
                rot.ravel(),
                np.array([color, color, color, 1], dtype=np.float32),
            )
            # MuJoCo renders metric depth through the segmentation pass.
            g.segid = scene.ngeom - 1

        tile([0.0, 0.0, -0.00010], 10 * cell, True)
        marker = cv2.aruco.generateImageMarker(FAMILY, code, 8)
        for i, j in np.argwhere(marker == 0):
            tile([(j - 3.5) * cell, (3.5 - i) * cell, -0.00002], cell, False)
    return truth


def viewer_tags(window, data, pair):
    with window.lock():
        window.user_scn.ngeom = 0
        draw_tags(window.user_scn, data, PAIR if pair else TABLE)


def render(rig, markers, name, h=960, w=1280):
    """Render a dedicated exposure with real z-buffer occlusion. No added mass or contact."""
    m, d = rig.model, rig.data
    cal = Calibration.from_camera(rig, name, h, w)
    display, quality = m.vis.global_, m.vis.quality
    saved = (display.offwidth, display.offheight, quality.offsamples)
    display.offwidth, display.offheight, quality.offsamples = w, h, 4
    try:
        with mj.Renderer(m, height=h, width=w) as renderer:
            renderer.update_scene(d, camera=name)
            scene = renderer.scene
            scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            scene.nlight = 1
            light = scene.lights[0]
            light.ambient[:] = 1
            light.diffuse[:] = light.specular[:] = 0
            truth = draw_tags(scene, d, markers)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
    finally:
        display.offwidth, display.offheight, quality.offsamples = saved
    return rgb, depth, cal, truth


def depth_centre(depth, K, quad, centre):
    """Intersect the central camera ray with a local plane fitted in inverse depth."""
    inner = (quad - centre) * 0.72 + centre
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(inner).astype(np.int32), 1)
    y, x = np.nonzero(mask)
    z = depth[y, x].astype(float)
    valid = np.isfinite(z) & (z > 0.05) & (z < 3)
    if len(z) < 64 or np.mean(valid) < 0.90:
        raise ValueError("tag_depth_missing")
    A = np.column_stack((x - centre[0], y - centre[1], np.ones_like(x)))
    coeff = np.linalg.lstsq(A[valid], 1 / z[valid], rcond=None)[0]
    if coeff[2] <= 0 or np.percentile(abs(z[valid] - 1 / (A[valid] @ coeff)), 95) > 0.002:
        raise ValueError("tag_depth_not_planar")
    return np.linalg.solve(K, [*centre, 1]) / coeff[2]


def estimate(rgb, cal, markers, depth=None, size=SIZE):
    if not np.isfinite(size) or size <= 0 or rgb.shape != (cal.height, cal.width, 3):
        raise ValueError("tag_calibration")
    if depth is not None and depth.shape != rgb.shape[:2]:
        raise ValueError("tag_depth_registration")
    if not all(np.isfinite(v).all() for v in [cal.K, cal.origin, cal.axes]):
        raise ValueError("tag_calibration")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 4
    corners, ids, _ = cv2.aruco.ArucoDetector(FAMILY, params).detectMarkers(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )
    if ids is None or sorted(ids.ravel()) != sorted(markers):
        raise ValueError("tag_ids_incomplete_or_ambiguous")
    outputs = {}
    world = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0.0]]) * (size / 2)
    for code, points in zip(ids.ravel().tolist(), corners, strict=True):
        quad = points.reshape(4, 2).astype(float)
        if np.min(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)) < 25:
            raise ValueError("tag_too_small")
        ok, rot, t = cv2.solvePnP(world, quad, cal.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
            raise ValueError("tag_pose")
        proj, _ = cv2.projectPoints(world, rot, t, cal.K, None)
        rmse = float(np.sqrt(np.mean(np.sum((quad - proj.reshape(4, 2)) ** 2, axis=1))))
        if not np.isfinite(rmse) or rmse > 0.85:
            raise ValueError("tag_reprojection")
        # Use intersection of projected diagonals, independent of PnP scale.
        p = np.c_[quad, np.ones(4)]
        middle = np.cross(np.cross(p[0], p[2]), np.cross(p[1], p[3]))
        centre = middle[:2] / middle[2]
        mono = t.ravel()
        measured = mono if depth is None else depth_centre(depth, cal.K, quad, centre)
        if abs(measured[2] - mono[2]) > 0.030:
            raise ValueError("tag_depth_disagreement")
        xyz = cal.origin + cal.axes @ measured
        xy = xyz[:2] - [markers[code][1], 0.0]
        outputs[code] = {
            "corners": quad.tolist(),
            "rmse_px": rmse,
            "xyz_m": xyz.tolist(),
            "mono_z_m": float(mono[2]),
            "mono_range_m": float(np.linalg.norm(mono)),
            "z_m": float(measured[2]),
            "range_m": float(np.linalg.norm(measured)),
            "anchor_xy": xy.tolist(),
        }
    return {i: outputs[i] for i in markers}


def acquire(rig, pair=False, *, depth=True):
    markers = PAIR if pair else TABLE
    rgb, metric, cal, truth = render(rig, markers, "head_rgb" if pair else "overhead")
    obs = estimate(rgb, cal, markers, metric if depth else None)
    return obs, rgb, cal, truth


def positions(obs):
    return np.array([row["anchor_xy"] for row in obs.values()])


def check(obs, pair):
    xy = positions(obs)
    if list(obs) != list(PAIR if pair else TABLE) or not np.isfinite(xy).all():
        raise ValueError("tag_id_order")
    if pair:
        from .fit_env import CENTER, SPAN

        if np.any(np.abs(xy - CENTER) > SPAN + 0.003):
            raise ValueError("tag_workspace")
    elif np.any(np.abs(xy - [[0.6, -0.145], [0.6, 0.145]]) > [0.05, 0.030]):
        raise ValueError("tag_workspace")
    return xy
