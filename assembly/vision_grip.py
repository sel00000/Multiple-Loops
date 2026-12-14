"""A true two-hand friction grasp on the V rig, with no object welds in the model."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import vision_camera as camera
from .cube_rebuild import Rejected
from .earth_dual import PREFIX
from .episodes import digest, write_json
from .transfer_cases import Case, piles
from .transfer_plan import physical
from .vision_motion import MotionBench
from .vision_task import viewer

PINCH = Case(
    "G",
    "2F-85 양손 마찰 파지",
    piles((-2, -0.85, "R"), (2, -0.85, "B")),
    piles((-1.6, 0.85, "R"), (1.6, 0.85, "B")),
    "pinch",
)
KEYS = ("R", "B")


def gap_mm(rig, side):
    """Minimum inner clearance of the two original pairs of oriented pad boxes."""
    m, d = rig.model, rig.data
    p = PREFIX[side]
    axis = d.body(p + "base").xmat.reshape(3, 3)[:, 1]
    gaps = []
    for level in (1, 2):
        gap = 0.0
        for finger, sign in (("left", -1), ("right", 1)):
            name = f"{p}{finger}_pad{level}"
            pad = d.geom(name)
            support = np.abs(axis @ pad.xmat.reshape(3, 3)) @ m.geom(name).size
            gap += sign * (pad.xpos @ axis) - support
        gaps.append(float(gap * 1000))
    return min(gaps)


class PinchBench(MotionBench):
    def __init__(self, seed=0):
        self.logs = []
        self.loaded = False
        self.retained = 0
        super().__init__(PINCH, seed=seed)
        if self.model.neq != 6 or len(self.hold_ids) or self.model.nu != 14:
            raise ValueError("pinch scene must contain only two 2F-85 transmissions")

    def forces(self):
        return np.array(
            [
                [self.normal_load(pads, {self.blocks[k]}) for pads in self.fingers[i]]
                for i, k in enumerate(KEYS)
            ]
        )

    def crossings(self):
        super().crossings()
        if self.loaded:
            if not self.data.eq_active.all() or not np.all(self.forces() > 0):
                raise Rejected("lost finger contact")
            self.retained += 1

    def tick(self, cmd=None, qref=None):
        super().tick(cmd, qref)
        d = self.data
        self.logs.append(
            (
                float(d.time),
                d.qpos.copy(),
                d.ctrl.copy(),
                self.mode,
                [gap_mm(self, i) for i in range(2)],
                self.forces(),
                self.loaded,
                d.xpos[[self.bids[k] for k in KEYS]].copy(),
            )
        )

    def close_to(self, value):
        self.mode = "grasp" if value else "open"
        for cmd in np.linspace(self.data.ctrl[self.grippers], np.full(2, value), 11)[
            1:
        ]:
            self.data.ctrl[self.grippers] = cmd
            self.tick()
        for _ in range(9):
            self.tick()
        return [gap_mm(self, i) for i in range(2)]

    def path(self, phase, points, height, ticks):
        self._sync(
            phase, {i: points[k] + [0, 0, height] for i, k in enumerate(KEYS)}, ticks, 5
        )


def run(seed=0, hook=None, captures=None):
    b = PinchBench(seed)
    b.controller = hook
    frames = camera.capture(b)
    goal = camera.goal_frames(PINCH)
    src = camera.estimate(frames, expected=KEYS)
    dst = camera.estimate(goal, expected=KEYS)
    b.targets = {i: b.blocks[k] for i, k in enumerate(KEYS)}
    b.close_to(0)
    b.path("index", src, 0.13, 22)
    b.path("approach", src, 0.001, 26)
    opening = [gap_mm(b, i) for i in range(2)]
    gap = b.close_to(34)
    if (
        not np.all(b.forces() > 0)
        or min(opening) < 84
        or max(abs(x - 80) for x in gap) > 1
    ):
        raise Rejected("bilateral pinch not confirmed")
    b.loaded = True
    b.path("lift", src, 0.13, 30)
    b.path("carry", dst, 0.13, 32)
    b.path("lower", dst, 0.003, 27)
    b.loaded = False
    b.close_to(0)
    b.path("withdraw", dst, 0.13, 32)
    b.targets.clear()
    b.stow()
    b.mode = "verify"
    scores = []
    for _ in range(26):
        b.tick()
        scores.append(physical(b))
    if min(s["matched"] for s in scores) != 2 or b.forces().any():
        raise Rejected("unstable release")
    trace = {
        k: np.asarray(v)
        for k, v in zip(
            ("seconds", "qpos", "ctrl", "phase", "gaps", "forces", "loaded", "xyz"),
            zip(*b.logs, strict=True),
            strict=True,
        )
    }
    held = trace["loaded"]
    rise = (trace["xyz"][held, :, 2].max(axis=0) - trace["xyz"][0, :, 2]) * 1000
    if min(rise) < 120 or not np.all(trace["forces"][held] > 0):
        raise Rejected("insufficient lift")
    if captures is not None:
        captures.mkdir(exist_ok=True, parents=True)
        for name, pics in (
            ("start", frames),
            ("reference", goal),
            ("end", camera.capture(b)),
        ):
            camera.save_frames(captures / (name + ".npz"), pics)
    report = {
        "rig": "A0912_V",
        "grippers": ["Robotiq 2F-85"] * 2,
        "seed": seed,
        "success": True,
        "commands": [0, 34, 0],
        "object_welds": len(b.hold_ids),
        "linkage_constraints": len(b.hand_ids),
        "opening_mm": opening,
        "pinched_mm": gap,
        "reopened_mm": [gap_mm(b, i) for i in range(2)],
        "lift_mm": rise.tolist(),
        "duration_s": round(held.sum() * 0.04, 3).item(),
        "loaded_contact_checks": b.retained,
        "min_force_n": trace["forces"][held].min(axis=0).tolist(),
        "elapsed_s": round(float(b.data.time), 2),
        "max_position_error_mm": max(
            v["mm"] for s in scores for v in s["items"].values()
        ),
        "state": scores[-1],
        "hold_samples": len(scores),
    }
    return report, trace


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--view", action="store_true")
    p.add_argument("--speed", type=float, default=1)
    for name in ("output", "trace", "captures"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args(argv)
    if a.seed < 0 or not np.isfinite(a.speed) or a.speed <= 0:
        p.error("use a non-negative seed and positive finite speed")
    try:
        with ExitStack() as stack:
            report, trace = run(
                a.seed, viewer(stack, a.speed) if a.view else None, a.captures
            )
        if a.trace:
            a.trace.parent.mkdir(parents=True, exist_ok=True)
            with a.trace.open("wb") as f:
                np.savez_compressed(f, **trace)
            report["trace"] = digest(a.trace)
        if a.output:
            write_json(a.output, report)
        print(json.dumps(report, indent=2))
    finally:
        camera.close_cameras()


if __name__ == "__main__":
    main()
