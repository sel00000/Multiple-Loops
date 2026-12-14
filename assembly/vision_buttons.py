"""Simultaneous, contact-confirmed button presses from two observed 4 × 6 boards."""

import numpy as np

from .cube_rebuild import Rejected
from .earth_dual import SIGNS
from .transfer_cases import neighbors, solve_puzzle
from .transfer_rig import LIT, TRAVEL, button
from .vision_motion import MotionBench


def route(keys, side, park):
    """Visit each assigned switch once, using a short return tour through its 4 × 3 half of the board."""
    rest = {k for k in keys if int(k % 6 >= 3) == side}
    path = []
    here = park.copy()
    while rest:
        k = min(rest, key=lambda j: (np.linalg.norm(point(j, side)[:2] - here[:2]), j))
        path.append(k)
        here = point(k, side)
        rest.remove(k)
    return path


def point(k, side):
    # Offset the inboard finger on the 32 mm cap to clear the opposite wrist.
    return button(k) + np.array([0.008, SIGNS[side] * 0.0335, -0.0027])


class ButtonBench(MotionBench):
    def switches(self):
        """Read the physics contacts at each 2 ms step, including simultaneous closures."""
        d = self.data
        for idx in np.flatnonzero(d.qpos[-24:] >= TRAVEL):
            k = int(idx)
            if k in self.active_keys:
                continue
            side = int(k % 6 >= 3)
            if self.targets.get(side) != self.keys[k] or not self.contacts_at(
                side, self.keys[k]
            ):
                raise Rejected("uncommanded_switch")
            force = self.normal_load(self.pads[side], {self.keys[k]})
            if force <= 0:
                raise Rejected("switch_force")
            self.active_keys.add(k)
            self.bits[neighbors(k)] ^= 1
            self.presses.append(
                {
                    "key": k,
                    "hand": side,
                    "time": float(d.time),
                    "force_n": float(force),
                    "depth_mm": float(d.qpos[-24 + k] * 1000),
                    "bits": self.bits.tolist(),
                }
            )
            for i in neighbors(k):
                self.model.geom_rgba[self.keys[i]] = np.fromstring(
                    LIT[self.bits[i]], sep=" "
                )
        self.active_keys = {k for k in self.active_keys if d.qpos[-24 + k] > 0.001}

    def press_pair(self, keys):
        n = len(self.presses)
        time = float(self.data.time)
        before = self.parallel_ticks
        if not keys or any(
            not 0 <= k < 24 or int(k % 6 >= 3) != side for side, k in keys.items()
        ):
            raise Rejected("invalid_press")
        self.targets = {i: self.keys[k] for i, k in keys.items()}
        for phase, z, ticks, dwell in (
            ("index", 0.050, 11, 2),
            ("approach", 0.009, 6, 0),
            ("touch", -0.0065, 10, 2),
            ("withdraw", 0.050, 8, 1),
        ):
            self._sync(
                phase,
                {i: point(k, i) + [0, 0, z] for i, k in keys.items()},
                ticks,
                dwell,
            )
        events = self.presses[n:]
        if (
            sorted(x["key"] for x in events) != sorted(keys.values())
            or self.active_keys
        ):
            raise Rejected("press_cycle")
        self.rounds.append(
            {
                "start": time,
                "end": float(self.data.time),
                "hands": list(keys),
                "keys": list(keys.values()),
                "parallel_ticks": self.parallel_ticks - before,
                "dual_hold_ticks": 0,
            }
        )
        self.targets.clear()
        self.target = None
        self.hand = -1


def solve(rig, observe, goal, seed=0):
    initial = observe(rig)["bits"]
    if rig.case.scored:
        keys = solve_puzzle(initial, goal["bits"])
        tracks = [route(keys, i, rig.park[i]) for i in range(2)]
        for j in range(max(map(len, tracks))):
            rig.press_pair({i: t[j] for i, t in enumerate(tracks) if j < len(t)})
    else:
        keys = np.random.default_rng(seed + 41).integers(0, 24, 12).tolist()
        for k in keys:
            rig.press_pair({int(k % 6 >= 3): k})
    rig.stow()
    if rig.case.scored and observe(rig)["bits"] != goal["bits"]:
        raise Rejected("board_mismatch")
    return keys
