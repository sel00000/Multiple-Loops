"""Replay every held-out BC command at 500 Hz, with no pose restores or IK.

The 25 Hz log contains pre-command poses and post-command forces. MuJoCo's
implicitfast step leaves contacts, body transforms and constraint forces at
the beginning of its 2 ms interval and integrates qpos/qvel to its end.
"""

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from .fit_env import (
    DECK,
    EDGE,
    FOLDER,
    HEIGHT,
    INNER,
    KEYS,
    LABELS,
    OUT,
    PERIOD,
    PREFIX,
    STEPS,
    SUBSTEPS,
    InsertionBench,
)
from .vision_rig import SPEED

SEEDS = tuple(range(62000, 62050))
N = STEPS * SUBSTEPS
DT = 0.002
OPEN = int(np.flatnonzero(LABELS == "open")[0]) * SUBSTEPS
LIFT = int(np.flatnonzero(LABELS == "lift")[0]) * SUBSTEPS
HOLD = 26


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(trials):
    bc = sorted((r for r in trials if r["mode"] == "bc"), key=lambda r: r["seed"])
    require(
        tuple(r["seed"] for r in bc) == SEEDS,
        "missing, duplicate or unexpected BC seed",
    )
    return bc


def load_trace(row):
    seed = row["seed"]
    raw = (FOLDER / f"bc/bc_{seed}.npz").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == row["sha256"], f"SHA-256 mismatch {seed}"
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        t = dict(f)
    shapes = {
        "state": (STEPS, 14),
        "forces": (STEPS, 2, 2),
        "rise": (STEPS, 2),
        "final": (HOLD, 2, 6),
    }
    require(
        t["seed"].item() == seed
        and t["qpos"].shape == (STEPS, t["end_qpos"].size)
        and all(t[key].shape == shape for key, shape in shapes.items())
        and np.array_equal(t["timestamp"], (np.arange(STEPS) * PERIOD).astype("f")),
        f"wrong seed, shape or clock {seed}",
    )
    return t


def check_model(b):
    m = b.model
    expected = set()
    for p in PREFIX:
        for name in ("left", "right"):
            expected.add(
                (
                    int(mj.mjtEq.mjEQ_CONNECT),
                    m.body(p + name + "_follower").id,
                    m.body(p + name + "_coupler").id,
                )
            )
        expected.add(
            (
                int(mj.mjtEq.mjEQ_JOINT),
                m.joint(p + "right_driver_joint").id,
                m.joint(p + "left_driver_joint").id,
            )
        )
    actual = set(zip(m.eq_type, m.eq_obj1id, m.eq_obj2id, strict=True))
    require(
        m.neq == 6 and actual == expected and b.data.eq_active.all(),
        "unexpected constraint",
    )
    ids = b.part_ids
    require(
        m.opt.timestep == DT
        and DT * SUBSTEPS == PERIOD
        and (N, SUBSTEPS, LIFT, OPEN) == (8980, 20, 2980, 6260)
        and m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
        and np.array_equal(m.opt.gravity, [0, 0, -9.81])
        and not m.opt.disableflags
        and m.nu == 14
        and m.actuator_ctrllimited.all()
        and m.actuator_forcelimited[b.grippers].all()
        and m.jnt_actfrclimited[b.joints].all()
        and m.jnt_limited[b.joints].all()
        and m.nmocap == 2
        and {m.body("socket_" + k).id for k in KEYS}
        == set(np.flatnonzero(m.body_mocapid >= 0))
        and not m.body_gravcomp[ids].any()
        and (m.body_parentid[ids] == 0).all()
        and (m.body_jntnum[ids] == 1).all()
        and (m.jnt_type[m.body_jntadr[ids]] == mj.mjtJoint.mjJNT_FREE).all()
        and np.allclose(m.body_mass[ids], 0.112, rtol=0, atol=1e-10),
        "unexpected dynamics or object support",
    )


def controls(b, actions):
    """Reconstruct the exact actuator interpolation without using the environment step."""
    m = b.model
    require(actions.shape == (STEPS, 14) and np.isfinite(actions).all(), "bad actions")
    target = actions.astype(float).reshape(STEPS, 2, 7)
    require(
        np.all((target[..., 6] >= 0) & (target[..., 6] <= 1)), "gripper command range"
    )
    start = b.data.ctrl.copy()
    commands = np.empty((STEPS, SUBSTEPS, m.nu))
    for segment, a in zip(commands, target, strict=True):
        end = start.copy()
        end[b.drives] = a[:, :6]
        end[b.grippers] = 255 * a[:, 6]
        segment[:] = start + np.arange(1, SUBSTEPS + 1)[:, None] * (
            (end - start) / SUBSTEPS
        )
        start = segment[-1]
    u = commands.reshape(N, m.nu)
    lo, hi = m.actuator_ctrlrange.T
    require(np.all((lo <= u) & (u <= hi)), "actuator range")
    rate = np.diff(u, axis=0, prepend=b.data.ctrl[None])[:, b.drives] / DT
    fraction = np.max(np.abs(rate) / (SPEED / PERIOD))
    require(fraction <= 1 + 1e-6, "command speed")
    return u, fraction


def pair_map(b):
    """Allowed pairs, with orientation sign for the force exerted on the cube."""
    pairs = {}
    for side, name in enumerate(KEYS):
        cube = b.blocks[name]
        rails = np.flatnonzero(b.model.geom_bodyid == b.model.body("socket_" + name).id)
        for part, geoms in enumerate((*b.fingers[side], [b.surface], rails)):
            for g in geoms:
                pairs[g, cube] = side, part, 1
                pairs[cube, g] = side, part, -1
    return pairs


class Samples:
    """One record per physics interval plus the last post-command observation."""

    def __init__(self, b):
        self.pairs = pair_map(b)
        self.pad_ids = np.array([sorted(side) for side in b.pads])
        self.payload_dofs = b.model.jnt_dofadr[b.model.body_jntadr[b.part_ids]][
            :, None
        ] + np.arange(6)
        self.socket = b.data.mocap_pos.copy()
        self.orientation = b.data.mocap_quat.copy()
        self.wrench = np.empty(6)
        self.pos = np.empty((N + 1, 2, 3))
        self.rot = np.empty((N + 1, 2, 3, 3))
        self.tool = np.empty_like(self.rot)
        self.tip = np.empty_like(self.pos)
        self.mid = np.empty_like(self.pos)
        self.load = np.zeros((N + 1, 2, 4))  # left, right, table, socket
        self.touch = np.zeros((N + 1, 2), bool)
        self.min_cosine = np.ones(2)
        self.max_vertical = np.zeros(2)
        self.pad_depth = np.zeros(2)
        self.torque = np.empty((N, 2, 6))
        self.driver = np.empty((N, 2))
        self.vel = np.empty((N, b.model.nv))
        self.q = np.empty((N, b.model.nq))

    def sample(self, b, i):
        m, d = b.model, b.data
        require(
            d.eq_active.all()
            and not (
                d.qfrc_applied.any()
                or d.xfrc_applied.any()
                or d.qfrc_actuator[self.payload_dofs].any()
                or d.warning.number.any()
            )
            and np.array_equal(self.socket, d.mocap_pos)
            and np.array_equal(self.orientation, d.mocap_quat),
            f"assistance, moved goal or simulation warning {b.seed} step {i}",
        )
        self.pos[i] = d.xpos[b.part_ids]
        self.rot[i] = d.xmat[b.part_ids].reshape(2, 3, 3)
        self.tool[i] = d.xmat[b.heads].reshape(2, 3, 3)
        self.tip[i] = d.xpos[b.heads]
        self.mid[i] = d.geom_xpos[self.pad_ids].mean(axis=1)
        if i < N:
            self.q[i] = d.qpos
            self.vel[i] = d.qvel
            self.torque[i] = d.qfrc_actuator[b.dofs]
            self.driver[i] = d.actuator_force[b.grippers]
        for j, c in enumerate(d.contact):
            key = c.geom1, c.geom2
            if key not in self.pairs:
                raise ValueError(f"unplanned collision {b.seed} step {i} geoms {key}")
            if c.dist > 0:
                continue
            side, part, sign = self.pairs[key]
            if part == 2:
                self.touch[i, side] = True
            mj.mj_contactForce(m, d, j, self.wrench)
            normal = self.wrench[0]
            self.load[i, side, part] += normal
            if part < 2 and normal > 0:
                # Left fingers face opposite local Y directions on the mirrored arms.
                n = c.frame[:3]
                cosine = (
                    sign * (1 if part != side else -1) * (n @ self.rot[i, side, :, 1])
                )
                self.min_cosine[side] = min(self.min_cosine[side], cosine)
                self.max_vertical[side] = max(self.max_vertical[side], abs(n[2]))
                self.pad_depth[side] = max(self.pad_depth[side], -c.dist)


def replay(b, actions, trace=None):
    check_model(b)
    commands, rate = controls(b, actions)
    m, d = b.model, b.data
    s = Samples(b)
    for i, cmd in enumerate(commands):
        j, sub = divmod(i, SUBSTEPS)
        if trace is not None and not sub:
            require(
                np.array_equal(trace["qpos"][j], d.qpos)
                and np.array_equal(trace["state"][j], b.state()),
                f"pose or encoder mismatch {b.seed} tick {j}",
            )
        d.ctrl[:] = cmd
        mj.mj_step(m, d)
        s.sample(b, i)
        if sub == SUBSTEPS - 1:
            # Match the controller's 25 Hz forward call, including solver warm start.
            mj.mj_forward(m, d)
            if trace is not None:
                loads = [
                    [b.normal_load(pads, {b.blocks[k]}) for pads in b.fingers[a]]
                    for a, k in enumerate(KEYS)
                ]
                require(
                    np.array_equal(loads, trace["forces"][j])
                    and np.array_equal(
                        d.xpos[b.part_ids, 2] - b.start[:, 2], trace["rise"][j]
                    ),
                    f"load or lift mismatch {b.seed} tick {j}",
                )
    s.sample(b, N)
    require(
        abs(d.time - N * DT) < 1e-9
        and np.isfinite(s.vel).all()
        and np.isfinite(s.q).all()
        and np.isfinite(s.load).all()
        and (s.load >= 0).all(),
        "invalid integrator state",
    )
    if trace is not None:
        require(
            np.array_equal(d.qpos, trace["end_qpos"]), f"final state mismatch {b.seed}"
        )
    return s, rate


def degrees(cosine):
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def limits(b, s, rate):
    m = b.model
    hinge = np.flatnonzero(m.jnt_limited)
    lo, hi = m.jnt_range[hinge].T
    q = s.q[:, m.jnt_qposadr[hinge]]
    margin = np.minimum(q - lo, hi - q)
    arms = np.isin(hinge, b.joints)
    hand = margin[:, ~arms]
    i, j = np.unravel_index(np.argmin(hand), hand.shape)
    speed = abs(s.vel[:, b.dofs])
    torque = abs(s.torque) / m.jnt_actfrcrange[b.joints, 1]
    drive = abs(s.driver) / m.actuator_forcerange[b.grippers, 1]
    require(
        max(torque.max(), drive.max()) <= 1 + 1e-9 and margin[:, arms].min() >= 0,
        "arm travel or actuator force",
    )
    return {
        "command_fraction": rate,
        "arm_min_margin_rad": margin[:, arms].min(),
        "arm_speed_rad_s": speed.max(),
        "arm_speed_vs_command_limit": (speed / (SPEED / PERIOD)).max(),
        "arm_torque_fraction": torque.max(),
        "hand_actuator_fraction": drive.max(),
        "hand_limit_excess_deg": np.rad2deg(max(0, -hand[i, j])),
        "hand_limit_joint": m.joint(hinge[~arms][j]).name,
        "hand_joints_outside_limits": [
            m.joint(h).name for h in hinge[~arms][(hand < 0).any(axis=0)]
        ],
        "hand_limit_time_s": (i + 1) * DT,
        "hand_limit_steps": int((hand < 0).any(axis=1).sum()),
    }


def geometry(b, s):
    """Recover seating tests at ALL timesteps from the eight actual cube corners."""
    corners = np.array(np.meshgrid(*[[-EDGE / 2, EDGE / 2]] * 3)).reshape(3, -1).T
    xyz = s.pos[:, :, None] + corners @ s.rot.swapaxes(-2, -1)
    xy = np.linalg.norm(s.pos[:, :, :2] - b.layout[2:], axis=2)
    margin = INNER / 2 - abs(xyz[..., :2] - b.layout[2:, None]).max(axis=(2, 3))
    depth = DECK + HEIGHT - xyz[:, :, corners[:, 2] < 0, 2].max(axis=2)
    angle = degrees((np.trace(s.rot, axis1=2, axis2=3) - 1) / 2)
    v = s.vel[:, s.payload_dofs]
    still = (np.linalg.norm(v[:, :, :3], axis=-1) < 0.01) & (
        np.linalg.norm(v[:, :, 3:], axis=-1) < 0.1
    )
    return np.stack(
        (xy, angle, margin, depth, s.touch, np.vstack(([False, False], still))), axis=2
    )


def check_score(b, s, t, row, rate, geom):
    at = np.arange(SUBSTEPS, N + 1, SUBSTEPS)
    end = geom[at[-HOLD:]]
    require(np.allclose(t["final"], end, rtol=0, atol=1e-8), "socket history mismatch")
    error, angle, margin, depth, support, still = end.transpose(2, 0, 1)
    clear = np.all(s.tip[at[-HOLD:], :, 2] > 0.34)
    opened = (s.q[at[-HOLD:] - 1][:, b.driver_ids].mean(2) / 0.8 < 0.015).all()
    high = (t["rise"] >= 0.06).all(1) & (t["forces"] > 0).all(axis=(1, 2))
    tests = {
        "initial_overlap": (
            np.linalg.norm(b.start[:, :2] - b.layout[2:], axis=1) > 0.125
        ).all(),
        "no_paired_lift": high.any(),
        "not_released": clear and opened and not t["forces"][-HOLD:].any(),
        "position": error.max() <= 0.0015,
        "rotation": angle.max() <= 1,
        "rim_overlap": margin.min() >= 0,
        "not_seated": depth.min() >= 0.0175 and support.all(),
        "motion": still.all(),
    }
    failed = [k for k, ok in tests.items() if not ok]
    require(
        row["success"] is (not failed)
        and row["failures"] == failed
        and row["reason"] == (failed[0] if failed else "success")
        and row["hold_samples"] == HOLD
        and np.array_equal(row["layout"], b.layout),
        f"score mismatch {b.seed}",
    )
    metrics = {
        "peak_speed_fraction": rate,
        "paired_lift_s": high.sum() * PERIOD,
        "max_xy_mm": 1000 * error.max(),
        "max_deg": angle.max(),
        "min_margin_mm": 1000 * margin.min(),
        "min_depth_mm": 1000 * depth.min(),
        "lift_mm": 1000 * t["rise"].max(0),
    }
    for name, value in metrics.items():
        require(
            np.allclose(row[name], value, rtol=0, atol=1e-8),
            f"{name} mismatch {b.seed}",
        )


def transport(s, geom, a):
    """Separate premature contact loss from the final unpowered settling interval."""
    force = s.load[:, a, :2]
    deck = s.load[:, a, 2] > 0
    wall = s.load[:, a, 3] > 0
    both = (force > 0).all(1)
    either = (force > 0).any(1)
    rise = s.pos[:, a, 2] - s.pos[0, a, 2]
    # Baseline archives have a lift, an opening command and a touchdown.
    # The open-jaw negative control deliberately has no lift or pinch.
    require(
        both.any() and (~deck[LIFT:OPEN]).any() and deck[OPEN:].any(),
        "missing grasp, lift or touchdown",
    )
    start = np.flatnonzero(~deck[LIFT:OPEN])[0] + LIFT
    land = np.flatnonzero(deck[OPEN:])[0] + OPEN
    first, last = np.flatnonzero(both)[[0, -1]]
    require((~either[OPEN:]).any(), "gripper never released")
    release = OPEN + np.flatnonzero(~either[OPEN:])[0]
    # A finger can briefly touch again after the cube has already landed.
    # Keep that separate from the unsupported fall into the socket.
    recontact = either[release:]
    carry = slice(start, OPEN)
    # Measure relative cube motion in a frame moving with the actual fingers.
    # The origin is the mean of the four pad boxes. Wrist axes remove rigid rotation.
    tool = s.tool[carry, a]
    local = np.einsum("nji,nj->ni", tool, s.pos[carry, a] - s.mid[carry, a])
    delta = 1000 * (local - local[0])
    rel = tool.swapaxes(1, 2) @ s.rot[carry, a]
    drift = degrees((np.einsum("nij,ij->n", rel, rel[0]) - 1) / 2)
    end = geom[N - (HOLD - 1) * SUBSTEPS :, a]
    horizontal = np.rad2deg(np.arcsin(np.clip(s.max_vertical[a], 0, 1)))
    face = degrees(s.min_cosine[a])
    return {
        "first_pad_s": np.flatnonzero(either)[0] * DT,
        "both_pads_s": first * DT,
        "lift_off_s": start * DT,
        "release_s": release * DT,
        "last_pad_clear_s": (np.flatnonzero(either)[-1] + 1) * DT,
        "touchdown_s": land * DT,
        "bilateral_steps": int(both.sum()),
        "loss_between_first_last_steps": int((~both[first : last + 1]).sum()),
        "loss_during_closing_steps": int((~both[first:start]).sum()),
        "loss_over_supported_deck_steps": int(
            (~both[first:start] & deck[first:start]).sum()
        ),
        "lift_to_open_steps": int(OPEN - start),
        "loss_before_open_steps": int((~both[carry]).sum()),
        "loss_above_60mm_steps": int(((rise >= 0.060) & ~both).sum()),
        "deck_retouch_before_open_steps": int(deck[carry].sum()),
        "deck_retouch_max_lift_mm": 1000 * rise[carry][deck[carry]].max(initial=0),
        "rim_steps": int(wall.sum()),
        "one_pad_steps": int((either & ~both).sum()),
        "only_one_pad_before_pinch_steps": int(either[:first].sum()),
        "only_one_pad_after_pinch_steps": int(either[last + 1 :].sum()),
        "no_table_load_after_touchdown_steps": int((~deck[land:]).sum()),
        "pad_recontact_steps": int(recontact.sum()),
        "pad_recontact_before_landing_steps": int(either[release:land].sum()),
        "pad_recontact_n": force[release:].max(),
        "touchdown_peak_load_n": s.load[land:, a, 2].max(),
        "touchdown_speed_mm_s": -1000 * s.vel[land - 1, s.payload_dofs[a, 2]],
        "ungripped_air_steps": int(
            (~either[start:land] & ~deck[start:land] & ~wall[start:land]).sum()
        ),
        "unsupported_after_release_ms": 1000
        * DT
        * int(
            (~either[release:land] & ~deck[release:land] & ~wall[release:land]).sum()
        ),
        "release_rise_mm": 1000 * rise[release],
        "release_depth_mm": 1000 * geom[release, a, 3],
        "release_margin_mm": 1000 * geom[release, a, 2],
        "peak_lift_mm": 1000 * rise.max(),
        "min_normal_before_open_n": force[carry].min(),
        "max_normal_n": force.max(),
        "max_pad_overlap_mm": s.pad_depth[a] * 1000,
        "normal_from_horizontal_deg": horizontal,
        "normal_from_expected_face_deg": face,
        "approach_from_vertical_deg": degrees(-tool[:, 2, 2]).max(),
        "opposed_side_grip": bool(face < 45 and horizontal < 45),
        "max_relative_drift_mm": np.linalg.norm(delta, axis=1).max(),
        "max_tangential_drift_mm": np.linalg.norm(delta[:, 1:], axis=1).max(),
        "max_downward_drift_mm": delta[:, 2].max(),
        "max_relative_rotation_deg": drift.max(),
        "max_xy_mm": end[:, 0].max() * 1000,
        "max_deg": end[:, 1].max(),
        "min_margin_mm": end[:, 2].min() * 1000,
        "min_depth_mm": end[:, 3].min() * 1000,
        "hold_bad_steps": int(
            (
                ~(
                    (end[:, 0] <= 0.0015)
                    & (end[:, 1] <= 1)
                    & (end[:, 2] >= 0)
                    & (end[:, 3] >= 0.0175)
                    & (end[:, 4] > 0)
                    & (end[:, 5] > 0)
                )
            ).sum()
        ),
    }


def audit_trial(row, trace=None, *, coupler_margin=0.0):
    t = load_trace(row) if trace is None else trace
    b = InsertionBench(row["seed"], coupler_margin=coupler_margin)
    s, rate = replay(b, t["action"], t)
    geom = geometry(b, s)
    check_score(b, s, t, row, rate, geom)
    high = (s.pos[:-1, :, 2] - s.pos[0, :, 2] >= 0.060).all(1)
    paired = high & (s.load[:-1, :, :2] > 0).all(axis=(1, 2))
    return {
        "seed": b.seed,
        "sha256": row["sha256"],
        "original_success": row["success"],
        "paired_60mm_s": DT * paired.sum(),
        "limits": limits(b, s, rate),
        "parts": {k: transport(s, geom, i) for i, k in enumerate(KEYS)},
    }


def open_test(row, trace=None, *, coupler_margin=0.0):
    t = load_trace(row) if trace is None else trace
    actions = t["action"].copy()
    actions[:, 6::7] = 0
    b = InsertionBench(row["seed"], coupler_margin=coupler_margin)
    s, _ = replay(b, actions)
    peak = 1000 * (s.pos[:, :, 2] - s.pos[0, :, 2]).max(axis=0)
    final = 1000 * np.linalg.norm(s.pos[-1, :, :2] - b.layout[2:], axis=1)
    require(
        peak.max() < 1e-5 and not s.load[:, :, :2].any() and final.min() > 1.5,
        "open-jaw control unexpectedly lifted or seated",
    )
    return {
        "seed": b.seed,
        "peak_lift_mm": peak.tolist(),
        "final_xy_mm": final.tolist(),
        "pad_load_n": s.load[:, :, :2].max(),
        "success": False,
        "reason": "no_paired_lift",
    }


def summary(records):
    parts = [(r["seed"], k, v) for r in records for k, v in r["parts"].items()]
    part_range = {}
    for name in parts[0][2]:
        if name == "opposed_side_grip":
            continue
        values = [(p[name], seed, k) for seed, k, p in parts]
        part_range[name] = {}
        for title, fn in (("min", min), ("max", max)):
            value, seed, k = fn(values, key=lambda x: x[0])
            part_range[name][title] = {"value": value, "seed": seed, "part": k}
    limit = {}
    for name in records[0]["limits"]:
        if name in (
            "hand_limit_joint",
            "hand_limit_time_s",
            "hand_joints_outside_limits",
        ):
            continue
        worst = min if name == "arm_min_margin_rad" else max
        trial = worst(records, key=lambda r: r["limits"][name])
        limit[name] = {"value": trial["limits"][name], "seed": trial["seed"]}
    return {
        "rollouts": len(records),
        "original_successes": sum(r["original_success"] for r in records),
        "physics_steps": len(records) * N,
        "parts": len(parts),
        "opposed_side_grips": sum(p["opposed_side_grip"] for _, _, p in parts),
        "parts_with_early_loss": sum(
            p["loss_before_open_steps"] > 0 for _, _, p in parts
        ),
        "parts_with_free_settling": sum(
            p["unsupported_after_release_ms"] > 0 for _, _, p in parts
        ),
        "parts_with_one_sided_contact": sum(
            p["one_pad_steps"] > 0 for _, _, p in parts
        ),
        "parts_with_closing_interruption": sum(
            p["loss_during_closing_steps"] > 0 for _, _, p in parts
        ),
        "parts_with_deck_retouch": sum(
            p["deck_retouch_before_open_steps"] > 0 for _, _, p in parts
        ),
        "parts_with_pad_recontact": sum(
            p["pad_recontact_steps"] > 0 for _, _, p in parts
        ),
        "trials_with_hand_limit_excess": sum(
            r["limits"]["hand_limit_steps"] > 0 for r in records
        ),
        "hand_joints_outside_limits": sorted(
            {j for r in records for j in r["limits"]["hand_joints_outside_limits"]}
        ),
        "paired_60mm_s": [fn(r["paired_60mm_s"] for r in records) for fn in (min, max)],
        "worst_limits": limit,
        "range_by_part": part_range,
    }


def audit(jobs):
    raw = (OUT / "trials.json").read_bytes()
    trials = rows(json.loads(raw))
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        control = pool.submit(open_test, trials[0])
        records = list(pool.map(audit_trial, trials))
    return {
        "schema": 1,
        "mujoco": mj.__version__,
        "trials_sha256": hashlib.sha256(raw).hexdigest(),
        "settings": {
            "dt_s": DT,
            "control_period_s": PERIOD,
            "duration_s": N * DT,
            "steps_per_trial": N,
            "opening_command_s": OPEN * DT,
            "command_speed_rad_s": (SPEED / PERIOD).tolist(),
            "arm_speed_reference": "Project command slew limit. No hardware velocity rating inferred.",
            "contact": "Sum positive MuJoCo normal force per finger across its two pad boxes, at nonpositive distance.",
            "transport": "First loss of table load in lift through the instant before the opening command.",
            "release": "First interval with neither finger loaded after the opening command. Record subsequent pad contacts separately. Touchdown is the first table load after opening.",
            "drift": "Peak displacement from lift-off in wrist axes about the four pad box centers' mean. Includes compliance.",
            "opposed_side_grip": "Each loaded normal on the cube within 45 degrees of its expected signed local Y axis and horizontal.",
            "hold": "501 samples spanning the last 1.0 s. Final errors include all intermediate physics intervals.",
            "limits": "Hand travel includes passive linkage joints subject to MuJoCo soft limits.",
        },
        "summary": summary(records),
        "open_grippers": control.result(),
        "trials": records,
    }


def publish(report, path, check):
    # Decimal rounding is for portable JSON output only. Trace anchors are compared exactly.
    report = json.loads(
        json.dumps(report, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )
    if check:
        require(
            json.loads(path.read_text(encoding="utf8")) == report,
            "contact audit differs",
        )
    else:
        path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument(
        "--check",
        action="store_true",
        help="recompute and compare contacts.json without writing",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("jobs must be positive")
    report = audit(args.jobs)
    path = OUT / "contacts.json"
    publish(report, path, args.check)
    print("Verified" if args.check else "Wrote", path)
    print(
        json.dumps(
            {k: v for k, v in report["summary"].items() if k != "range_by_part"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
