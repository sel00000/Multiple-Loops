"""Paired sensor-shift experiment. No changes to the primary policy or score."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import fit_camera
from .episodes import digest, write_json
from .fit_env import OUT, InsertionBench
from .fit_rollout import TEST, TRAIN, execute, parallel

# The entire nonzero integer grid [-2,2]^2, once per layout at a fixed assignment.
OFFSETS = tuple(xy for xy in product(range(-2, 3), repeat=2) if xy != (0, 0))
SEEDS = tuple(range(63000, 63000 + len(OFFSETS)))
REFERENCE = OUT / "start.png"
RADIUS = 4


def shift(rgb, dx, dy):
    """Move pixels. No motion of the camera, arms or fixtures."""
    return cv2.warpAffine(
        rgb,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (rgb.shape[1], rgb.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )


def register(reference, image):
    """Independently match the two stationary table borders with arms at home."""
    for a in (reference, image):
        if a.dtype != np.uint8 or a.shape != (fit_camera.HEIGHT, fit_camera.WIDTH, 3):
            raise ValueError("invalid frame")
    matches = []
    r = RADIUS
    for x in (6, 208):
        template = reference[20:172, x : x + 42]
        region = image[20 - r : 172 + r, x - r : x + 42 + r]
        response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(response)
        if score < 0.99 or not np.isfinite(score) or max(abs(u - r), abs(v - r)) >= r:
            raise ValueError("unreliable border registration")
        matches.append((u - r, v - r))
    if matches[0] != matches[1]:
        raise ValueError("border offsets disagree")
    dx, dy = matches[0]
    return shift(image, -dx, -dy), matches[0]


def reference_image(trained, *, checkpoint=None):
    # A freshly rendered training corpus may differ between OpenGL implementations.
    path = REFERENCE if checkpoint is None else Path(checkpoint).with_name("start.png")
    with Image.open(path if path.is_file() else REFERENCE) as image:
        ref = np.asarray(image.convert("RGB"))
    if (
        hashlib.sha256(ref.tobytes()).hexdigest()
        != trained.report["demonstrations"][0]["initial_rgb_sha256"]
    ):
        raise ValueError("reference is not the training frame")
    return ref


def compare(index, *, checkpoint=None):
    from .fit_eval import policy

    seed = SEEDS[index]
    dx, dy = OFFSETS[index]
    exposure = (1.0, 0.8)[index % 2]
    trained = policy() if checkpoint is None else policy(checkpoint)
    ref = reference_image(trained, checkpoint=checkpoint)
    b = InsertionBench(seed)
    image = shift(fit_camera.render(b, exposure=exposure), dx, dy)
    result = {"seed": seed, "shift": [dx, dy], "exposure": exposure}
    for name in ("original", "registered"):
        rig = InsertionBench(seed)
        observed = image
        try:
            if name == "registered":
                observed, offset = register(ref, image)
                result["estimate"] = list(offset)
            commands = trained(observed, rig.state()).astype(np.float32)
        except ValueError as exc:
            result[name] = {"success": False, "reason": "vision", "detail": str(exc)}
            continue
        row, _ = execute(rig, commands)
        # Simulator coordinates only enter the diagnostic after execution.
        row["camera_mm"] = float(
            np.linalg.norm(fit_camera.detect(observed) - rig.layout, axis=1).max()
            * 1000
        )
        result[name] = row
    return result


def study(jobs):
    from .fit_eval import POLICY, stats

    if (set(TRAIN) | set(TEST)) & set(SEEDS):
        raise ValueError("calibration and policy seed overlap")
    sha = digest(POLICY)
    rows = list(parallel(compare, range(len(OFFSETS)), jobs))
    if sha != digest(POLICY):
        raise ValueError("model changed")
    report = {
        "checkpoint_sha256": sha,
        "reference_sha256": digest(REFERENCE),
        "reference_seed": TRAIN[0],
        "scope": "Pixel translation only, no physical camera perturbation. Each of 24 different layouts uses a distinct nonzero integer shift in [-2,2]^2. Same exposure, pose and policy in each pair.",
        "matched": sum(r.get("estimate") == r["shift"] for r in rows),
        **{name: stats([r[name] for r in rows]) for name in ("original", "registered")},
    }
    print(report)
    write_json(OUT / "registration.json", report | {"pairs": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    study(parser.parse_args().jobs)
