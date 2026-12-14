"""Policy-visible signals. Only depth and camera calibration are used for XYZ."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .scene import HEIGHT, MARKER_OFFSET, WIDTH

N_POINTS = 512


@dataclass
class Observation:
    time: float
    state: np.ndarray
    velocity: np.ndarray
    tcp: np.ndarray
    rotation: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray


class Camera:
    def __init__(self, arm):
        self.arm = arm
        self.renderer = mj.Renderer(arm.model, height=HEIGHT, width=WIDTH)
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = [1, 0, 0, 0, 1, 0]
        self.options.sitegroup[:] = 0
        camera = arm.data.camera("overhead")
        self.calibration = {
            "marker_offset": 0.079 if arm.name == "satellite_join" else MARKER_OFFSET,
            "origin": camera.xpos.tolist(),
            "rotation": camera.xmat.reshape(3, 3).tolist(),
            "fovy": float(arm.model.cam_fovy[0]),
            "resolution": [HEIGHT, WIDTH],
        }

    def read(self, t):
        arm, r = self.arm, self.renderer
        d = arm.data
        r.update_scene(d, camera="overhead", scene_option=self.options)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        return Observation(
            t,
            arm.state,
            np.array([d.joint(f"joint_{i}").qvel[0] for i in range(1, 7)]),
            arm.tcp,
            d.site_xmat[arm.site].reshape(3, 3).copy(),
            rgb,
            depth,
        )

    def close(self):
        self.renderer.close()


class Projection:
    def __init__(self, calibration):
        self.tags = calibration.get("apriltag")
        self.marker_offset = calibration.get("marker_offset", MARKER_OFFSET)
        h, w = calibration["resolution"]
        focal = h / (2 * np.tan(np.deg2rad(calibration["fovy"]) / 2))
        v, u = np.indices((h, w), dtype=np.float32)
        rays = np.stack(
            ((u + 0.5 - w / 2) / focal, (h / 2 - 0.5 - v) / focal, -np.ones_like(u)), axis=-1
        )
        self.rays = rays @ np.asarray(calibration["rotation"], np.float32).T
        self.origin = np.asarray(calibration["origin"], np.float32)

    def anchors(self, rgb, depth):
        """Locate the two deck centres from red/green fiducials in the initial RGB-D frame."""
        if self.tags is not None:
            from .apriltag import check

            return check({int(k): v for k, v in self.tags.items()}, pair=False)
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        out = []
        for mask in [(r > 150) & (g < 55) & (b < 55), (g > 150) & (r < 55) & (b < 55)]:
            if mask.sum() < 12:
                raise ValueError("marker_missing")
            xyz = self.origin + self.rays[mask] * depth[mask, None]
            if np.ptp(xyz[:, 2]) > 0.004:
                raise ValueError("marker_depth")
            out.append(xyz.mean(axis=0)[:2] - [self.marker_offset, 0])
        a, b = out
        if not 0.22 < b[1] - a[1] < 0.36 or abs(a[0] - b[0]) > 0.10:
            raise ValueError("marker_layout")
        return np.array(out)

    def cloud(self, depth):
        xyz = self.rays * depth[..., None] + self.origin
        mask = (
            (xyz[..., 2] > 0.115)
            & (xyz[..., 2] < 0.39)
            & (np.abs(xyz[..., 0] - 0.6) < 0.142)
            & (np.abs(xyz[..., 1]) < 0.265)
        )
        pts = xyz[mask]
        if len(pts) < N_POINTS:
            raise ValueError("depth_coverage")
        # Deterministic stratified pixels within a fixed workspace. No simulator labels.
        return pts[np.linspace(0, len(pts) - 1, N_POINTS, dtype=int)]
