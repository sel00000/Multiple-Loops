"""Run the Earth-gravity bench in MuJoCo or inspect its measured joint trace."""

import argparse
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np

from .cube_rebuild import PERIOD
from .earth_dual import GroundRig
from .earth_learning import DualClone, read, require, validate
from .earth_sensing import REPEATS, STD, measure
from .episodes import digest, write_json
from .scene import ROOT

RESULT = ROOT / "results/earth_dual"
FIELDS = ("part", "phase", "time", "qpos", "ctrl", "active", "support")


def load_run(folder=RESULT):
    file = folder / "replay.npz"
    r = read(file.with_suffix(".json"))
    validate(r)
    require(
        r["success"]
        and r["policy"] == "bc"
        and r["trace"] == digest(file)
        and r["model"] == digest(folder / "dual.npz"),
        "unverified recording",
    )
    with np.load(file, allow_pickle=False) as data:
        trace = {name: data[name] for name in FIELDS}
    n = len(trace["time"])
    require(
        all(len(a) == n for a in trace.values())
        and np.allclose(trace["time"], np.arange(1, n + 1) * PERIOD, rtol=0, atol=1e-8)
        and np.isclose(trace["time"][-1], r["time_s"]),
        "trace timing mismatch",
    )
    return r, trace


@contextmanager
def native(m, d):
    import mujoco.viewer

    m.vis.global_.fovy = 32
    # MuJoCo 4 starts a daemon renderer. Let it finish destroying its GLFW
    # context before Python starts interpreter teardown.
    original = set(threading.enumerate())
    renderers = []
    try:
        with mujoco.viewer.launch_passive(
            m, d, show_left_ui=False, show_right_ui=False
        ) as window:
            renderers = [
                t
                for t in threading.enumerate()
                if t not in original and "_launch_internal" in t.name
            ]
            yield window
            wait_until(window, time.monotonic() + 1.5)
    finally:
        for thread in renderers:
            thread.join(timeout=5.0)


def wait_until(window, deadline):
    while window.is_running() and (delay := deadline - time.monotonic()) > 0:
        time.sleep(min(delay, 0.025))


def camera(window, index, phase, panels, previous):
    final = phase in ("upright", "land", "verify")
    key = 10 if panels and final else index if panels and index >= 6 else -1
    if previous != key:
        with window.lock():
            cam = window.cam
            cam.lookat[:] = (
                [0.60, 0, 0.4]
                if key < 0
                else [0.6, 0, 0.22]
                if key == 10
                else [0.548, 0, 0.245]
            )
            cam.azimuth, cam.elevation, cam.distance = (
                (178, -24, 2.60)
                if key < 0
                else (135, -28, 0.45)
                if key == 10
                else (252 if key % 2 else 108, -30, 0.5)
            )
    return key


def replay(rig, trace, speed, panels):
    # Display measured poses only. A replay never participates in scoring.
    m = rig.model
    d = mj.MjData(m)
    d.eq_active[:] = False
    times = trace["time"]
    start = 0
    if panels:
        rows = np.flatnonzero((trace["part"] == 6) & (trace["phase"] == "lower"))
        require(rows.size > 0, "missing panel view")
        start = rows[0]
    with native(m, d) as window:
        t0 = time.monotonic()
        last = None
        j = start
        while window.is_running():
            last = camera(
                window, int(trace["part"][j]), trace["phase"][j], panels, last
            )
            with window.lock():
                d.time = times[j]
                d.qpos[:] = trace["qpos"][j]
                d.ctrl[:] = trace["ctrl"][j]
                mj.mj_forward(m, d)
            window.sync()
            if j == len(times) - 1:
                break
            wait_until(window, t0 + (times[j + 1] - times[start]) / speed)
            elapsed = times[start] + (time.monotonic() - t0) * speed
            j = min(
                len(times) - 1,
                max(j + 1, np.searchsorted(times, elapsed, side="right") - 1),
            )


class VisibleRig(GroundRig):
    """Run the same physics and controls, synchronizing MuJoCo as the task runs."""

    def __init__(self, speed, panels):
        super().__init__()
        self.speed = speed
        self.panels = panels

    def run(self, *args, **kwargs):
        with native(self.model, self.data) as self.window:
            self.t0 = self.next_draw = time.monotonic()
            self.last_view = None
            return super().run(*args, **kwargs)

    def step_pose(self, a):
        super().step_pose(a)
        if not self.window.is_running():
            raise KeyboardInterrupt("MuJoCo viewer closed")
        now = time.monotonic()
        if now >= self.next_draw or self.phase == "verify":
            self.last_view = camera(
                self.window, self.index, self.phase, self.panels, self.last_view
            )
            self.window.sync()
            self.next_draw = now + 1 / 30
        wait_until(self.window, self.t0 + self.data.time / self.speed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=8100)
    p.add_argument("--policy", choices=["bc", "expert"], default="bc")
    p.add_argument("--noise", type=float, help="XY in mm, yaw in degrees (std)")
    p.add_argument("--checkpoint", type=Path, default=RESULT / "dual.npz")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--view", action="store_true", help="show the running physics in MuJoCo"
    )
    p.add_argument(
        "--replay",
        action="store_true",
        help="open the packaged trial without recomputing physics",
    )
    p.add_argument(
        "--panels",
        action="store_true",
        help="zoom on the panels, skipping to them during replay",
    )
    p.add_argument(
        "--readings",
        type=int,
        default=1,
        choices=REPEATS,
        help="repeated sensing uses the fixed 0.20 mm / degree holdout protocol",
    )
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()
    if not 0 < args.speed <= 100:
        p.error("speed must be in (0,100]")
    show = args.view or args.replay or args.panels
    if args.readings > 1 and (
        args.policy != "bc" or args.noise not in (None, STD) or args.replay
    ):
        p.error("repeated sensing requires --policy bc and --noise 0.2 on a new trial")
    rig = (
        VisibleRig(args.speed, args.panels) if show and not args.replay else GroundRig()
    )
    if args.replay:
        if (
            args.policy != "bc"
            or args.seed != 8100
            or args.noise
            or args.checkpoint != RESULT / "dual.npz"
        ):
            p.error("--replay always uses the packaged trial")
        r, trace = load_run()
    else:
        model = DualClone.load(args.checkpoint) if args.policy == "bc" else None
        if args.readings > 1:
            r = measure(rig, model, args.seed, args.readings)
        else:
            r = rig.run(args.seed, args.noise or 0.0, model, verbose=show)
        if model is not None:
            r["model"] = digest(args.checkpoint)
        validate(r)
    if args.output:
        write_json(args.output, r)
    brief = {
        k: r[k]
        for k in (
            "task",
            "policy",
            "seed",
            "noise",
            "success",
            "reason",
            "max_hold_mm_deg",
            "time_s",
        )
    }
    brief["readings"] = args.readings
    brief["installed"] = len(r["parts"])
    brief["panel_travel_mm"] = [round(x["travel_mm"], 3) for x in r["parts"][6:]]
    print(json.dumps(brief, allow_nan=False), flush=True)
    if args.replay:
        replay(rig, trace, args.speed, args.panels)
    return 0 if r["success"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
