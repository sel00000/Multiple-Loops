"""Measure RGB centre errors independently of insertion training and evaluation."""

from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from . import fit_camera as camera
from . import fit_env as env
from .episodes import digest, write_json

SEEDS = range(1200)
EXPOSURES = (1.0, 0.7, 0.86)
OBJECTS = ("red_cube", "blue_cube", "red_socket", "blue_socket")
PARK_SEED = 121


def measure():
    """Move the four test objects between renders. Keep the robot parked."""
    b = env.InsertionBench(PARK_SEED)
    m, d = b.model, b.data
    errors = np.empty((len(SEEDS), len(OBJECTS)))
    try:
        for seed in SEEDS:
            xy = env.layout(seed)
            for i, k in enumerate(env.KEYS):
                d.joint("free_" + k).qpos[:2] = xy[i]
                d.mocap_pos[m.body("socket_" + k).mocapid[0], :2] = xy[i + 2]
            mj.mj_forward(m, d)
            rgb = camera.render(b, exposure=EXPOSURES[seed % len(EXPOSURES)])
            try:
                estimated = camera.detect(rgb)
            except ValueError as exc:
                raise ValueError(f"failed to detect layout {seed}") from exc
            if estimated.shape != xy.shape or not np.isfinite(estimated).all():
                raise ValueError(f"invalid detection for layout {seed}")
            errors[seed] = np.linalg.norm(estimated - xy, axis=1) * 1000
    finally:
        camera.close()
    return errors


def summary(errors):
    return {
        "centres": int(errors.size),
        "mean_mm": float(np.mean(errors)),
        "p95_mm": float(np.percentile(errors, 95)),
        "max_mm": float(np.max(errors)),
    }


def run():
    errors = measure()
    fovx = np.degrees(2 * np.arctan(camera.WIDTH / (2 * camera.FOCAL)))
    files = (Path(__file__), Path(camera.__file__), Path(env.__file__))
    return {
        "layouts": len(SEEDS),
        **summary(errors),
        "by_object": {k: summary(errors[:, i]) for i, k in enumerate(OBJECTS)},
        "by_exposure": {
            str(e): summary(errors[i :: len(EXPOSURES)])
            for i, e in enumerate(EXPOSURES)
        },
        "recipe": {
            "command": "python -m assembly.fit_calibration",
            "method": "Park arms once, set both cubes and both sockets to fit_env.layout(seed), forward kinematics, render a single RGB frame and measure Euclidean XY error of each detected centre. No policy or robot motion.",
            "park_seed": PARK_SEED,
            "layout_seeds_inclusive": [SEEDS.start, SEEDS.stop - 1],
            "exposure_cycle": list(EXPOSURES),
            "image_wh": [camera.WIDTH, camera.HEIGHT],
            "camera_xyz_m": camera.HEAD.tolist(),
            "look_at_xyz_m": camera.LOOKAT.tolist(),
            "fov_xy_deg": [float(fovx), camera.FOVY],
            "mujoco": mj.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "source_sha256": {file.name: digest(file) for file in files},
        },
    }


if __name__ == "__main__":
    report = run()
    write_json(env.OUT / "detection.json", report)
    print(report)
