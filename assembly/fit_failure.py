"""Diagnose a one-pixel shift and a separate fixed-camera extrinsic sweep.

Run from the repository root with python -m assembly.fit_failure --jobs 8.
Use --check to verify saved results and the original benchmark without GL.
"""

import argparse
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import fit_camera as camera
from .episodes import digest, write_json
from .fit_env import EDGE, KEYS, LABELS, OUT, PERIOD, STEPS, SUBSTEPS, InsertionBench
from .fit_policy import load
from .fit_registration import REFERENCE, reference_image, register, shift
from .fit_rollout import TEST, TRAIN, execute
from .vision_grip import gap_mm

SEEDS = TEST[:10]
POLICY = OUT / "policy.npz"
PATHS = {"pixel": OUT / "failure.json", "pose": OUT / "pose.json"}
AXES = {"roll": camera.FORWARD, "pitch": camera.RIGHT, "yaw": camera.UP}
POSES = tuple(product(AXES, (0.2, -0.2))) + tuple(product("yxz", (2, -2, 5, -5)))
DT = PERIOD / SUBSTEPS
CLOSE = np.flatnonzero(LABELS == "close")
VIEWS = ("raw", "aligned")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def controller():
    model = load(POLICY)
    require(
        tuple(model.report["train_seeds"]) == TRAIN and not set(SEEDS) & set(TRAIN),
        "split mismatch",
    )
    return model, reference_image(model)


def render_pose(b, axis, amount):
    """Render with altered rays in an isolated worker. Restore calibration before detection."""
    require((axis, amount) in POSES, "unknown camera perturbation")
    head = camera.HEAD.copy()
    rot = np.eye(3)
    if axis in AXES:
        rot = Rotation.from_rotvec(AXES[axis] * np.deg2rad(amount)).as_matrix()
    else:
        head["xyz".index(axis)] += amount / 1000
    with patch.multiple(
        camera, HEAD=head, FORWARD=rot @ camera.FORWARD, UP=rot @ camera.UP
    ):
        return camera.render(b)


def view_trial(seed, rgb, align):
    model, ref = controller()
    offset = None
    if align:
        try:
            rgb, offset = register(ref, rgb)
        except ValueError as exc:
            return {
                "seed": seed,
                "success": False,
                "reason": "vision",
                "detail": str(exc),
                "stage": "registration",
            }, {}
    try:
        xy = camera.detect(rgb)
    except ValueError as exc:
        return {
            "seed": seed,
            "success": False,
            "reason": "vision",
            "detail": str(exc),
            "stage": "detection",
        }, {}
    b = InsertionBench(seed)
    actions = model(rgb, b.state()).astype(np.float32)
    result, trace = execute(b, actions)
    result.update(
        detected_shift_px=list(offset) if offset is not None else None,
        detection_xy_m=xy.tolist(),
        camera_mm=float(np.linalg.norm(xy - b.layout, axis=1).max() * 1000),
        initial_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
    )
    return result, trace


def contacts(seed, trace):
    """Replay the exact interpolation, reading contacts on every 2 ms solver step.

    Compare the replay with every recorded pose. Only commands enter the plant.
    """
    b = InsertionBench(seed)
    m, d = b.model, b.data
    pads = {
        g: (i, j)
        for i, pair in enumerate(b.fingers)
        for j, finger in enumerate(pair)
        for g in finger
    }
    blocks = {b.blocks[k]: i for i, k in enumerate(KEYS)}
    rails = {i for i in range(m.ngeom) if m.geom(i).name.startswith("rail_")}
    forces = np.zeros((STEPS * SUBSTEPS, 2, 2))
    rail = np.zeros((STEPS * SUBSTEPS, 2), bool)
    support = np.zeros_like(rail)
    first = [None, None]
    gaps = np.empty((STEPS, 2))
    centres = np.empty((STEPS, 2, 3))
    tcp = np.empty_like(centres)
    wrench = np.empty(6)
    for j, action in enumerate(trace["action"]):
        require(
            np.array_equal(d.qpos, trace["qpos"][j]), f"replay diverged at step {j}"
        )
        u = action.astype(float).reshape(2, 7)
        start = d.ctrl.copy()
        goal = start.copy()
        goal[b.drives] = u[:, :6]
        goal[b.grippers] = 255 * u[:, 6]
        delta = (goal - start) / SUBSTEPS
        for sub in range(SUBSTEPS):
            t = j * SUBSTEPS + sub
            d.ctrl[:] = start + (sub + 1) * delta
            mj.mj_step(m, d)
            for idx, (g, h) in enumerate(d.contact.geom):
                if g not in blocks:
                    if h not in blocks:
                        continue
                    g, h = h, g
                if d.contact.dist[idx] > 0:
                    continue
                i = blocks[g]
                if h == b.surface:
                    support[t, i] = True
                if h in rails:
                    rail[t, i] = True
                if h not in pads:
                    continue
                side, finger = pads[h]
                require(i == side, "wrong cube contacted")
                mj.mj_contactForce(m, d, idx, wrench)
                forces[t, i, finger] += wrench[0]
                if first[i] is None and wrench[0] > 0:
                    first[i] = {
                        "step": j,
                        "phase": str(LABELS[j]),
                        "solver_tick": t,
                        "step_end_s": round((t + 1) * DT, 6),
                        "pad": m.geom(int(h)).name,
                        "offset_from_centre_mm": (
                            (d.contact.pos[idx] - d.xpos[b.part_ids[i]]) * 1000
                        ).tolist(),
                    }
        mj.mj_forward(m, d)
        gaps[j] = [gap_mm(b, i) for i in range(2)]
        centres[j] = d.xpos[b.part_ids]
        tcp[j] = d.xpos[b.heads]
    require(
        np.array_equal(d.qpos, trace["end_qpos"]) and not d.warning.number.any(),
        "invalid final replay",
    )
    detail = {}
    a, z = CLOSE[0] - 1, CLOSE[-1]
    for i, k in enumerate(KEYS):
        touched = forces[:, i] > 0
        displacement = (centres[:, i] - b.start[i]) * 1000
        final = trace["final"][:, i]
        detail[k] = {
            "first_contact": first[i],
            "unilateral_s": round(float((touched.sum(axis=1) == 1).sum() * DT), 6),
            "bilateral_s": round(float(touched.all(axis=1).sum() * DT), 6),
            "peak_normal_n": forces[:, i].max(axis=0).tolist(),
            "unsupported_ticks": int((~support[:, i]).sum()),
            "rail_contact_ticks": int(rail[:, i].sum()),
            "opening_mm": float(gaps[0, i]),
            "gap_before_close_mm": float(gaps[a, i]),
            "gap_end_close_mm": float(gaps[z, i]),
            "tcp_before_close_relative_to_start_mm": (
                (tcp[a, i] - b.start[i]) * 1000
            ).tolist(),
            "max_xy_displacement_mm": float(
                np.linalg.norm(displacement[:, :2], axis=1).max()
            ),
            "final_displacement_mm": displacement[-1].tolist(),
            "final_error_mm": float(final[-1, 0] * 1000),
            "min_wall_margin_mm": float(final[:, 2].min() * 1000),
            "min_vertical_depth_mm": float(final[:, 3].min() * 1000),
        }
    return detail


def pixel(seed):
    b = InsertionBench(seed)
    model, ref = controller()
    rgb = camera.render(b)
    baseline = model(rgb, b.state()).astype(np.float32)
    moved = shift(rgb, 1, 0)
    fixed, offset = register(ref, moved)
    require(offset == (1, 0), "incorrect registration")
    xy = camera.detect(rgb)
    depth = (b.start - camera.HEAD) @ camera.FORWARD
    item = {
        "seed": seed,
        "nominal_detection_xy_m": xy.tolist(),
        "one_pixel_y_mm": ((camera.detect(moved) - xy)[:, 1] * 1000).tolist(),
        "cube_width_at_centre_depth_px": (EDGE * camera.FOCAL / depth).tolist(),
        "changed_border_pixels_after_alignment": int(
            np.any(fixed != rgb, axis=2).sum()
        ),
        "nominal_action_sha256": hashlib.sha256(baseline.tobytes()).hexdigest(),
    }
    for name in VIEWS:
        result, trace = view_trial(seed, moved, name == "aligned")
        require(bool(trace), f"{name} incomplete replay for seed {seed}")
        diff = abs(trace["action"] - baseline).reshape(STEPS, 2, 7)
        result.update(
            action_identical_to_baseline=np.array_equal(baseline, trace["action"]),
            max_arm_command_difference_rad=float(diff[:, :, :6].max()),
            max_gripper_command_difference=float(diff[:, :, 6].max()),
            command_before_closure=trace["action"][CLOSE[0] - 1].tolist(),
            command_end_closure=trace["action"][CLOSE[-1]].tolist(),
            detail=contacts(seed, trace),
        )
        item[name] = result
    return item


def pose(seed, axis, amount):
    image = render_pose(InsertionBench(seed), axis, amount)
    return {
        "seed": seed,
        "axis": axis,
        "amount": amount,
        "unit": "deg" if axis in AXES else "mm",
        **{name: view_trial(seed, image, name == "aligned")[0] for name in VIEWS},
    }


def worker(condition):
    try:
        return pixel(*condition) if len(condition) == 1 else pose(*condition)
    except (
        mj.FatalError,
        FloatingPointError,
        np.linalg.LinAlgError,
        ValueError,
    ) as exc:
        raise ValueError(f"diagnostic failed at {condition}: {exc}") from exc


def cases(mode):
    return (
        [(seed,) for seed in SEEDS]
        if mode == "pixel"
        else [(seed, axis, delta) for axis, delta in POSES for seed in SEEDS]
    )


def counts(rows):
    out = {}
    for name in VIEWS:
        reasons = Counter(row[name]["reason"] for row in rows)
        out[name] = {"n": len(rows), "ok": reasons["success"], "reasons": dict(reasons)}
    return out


def summary(mode, rows):
    result = counts(rows)
    if mode == "pose":
        result["conditions"] = [
            {
                "axis": axis,
                "amount": delta,
                "unit": "deg" if axis in AXES else "mm",
                **counts(
                    [r for r in rows if (r["axis"], r["amount"]) == (axis, delta)]
                ),
            }
            for axis, delta in POSES
        ]
    else:
        for name in VIEWS:
            parts = [v for r in rows for v in r[name]["detail"].values()]
            result[name].update(
                peak_xy_mm=max(r[name]["max_xy_mm"] for r in rows),
                peak_camera_mm=max(r[name]["camera_mm"] for r in rows),
                upper_edge_first_contacts=sum(
                    v["first_contact"] is not None
                    and v["first_contact"]["offset_from_centre_mm"][2] > 39
                    for v in parts
                ),
                cubes_without_bilateral_contact=sum(
                    v["bilateral_s"] == 0 for v in parts
                ),
                cubes_always_supported=sum(v["unsupported_ticks"] == 0 for v in parts),
                rail_contact_ticks=sum(v["rail_contact_ticks"] for v in parts),
                identical_action_sequences=sum(
                    r[name]["action_identical_to_baseline"] for r in rows
                ),
            )
    return result


def recipe(mode):
    return {
        "command": f"python -m assembly.fit_failure {mode} --jobs 8",
        "seeds": list(SEEDS),
        "image_wh": [camera.WIDTH, camera.HEIGHT],
        "focal_px": float(camera.FOCAL),
        "physics_hz": round(1 / DT),
        "command_hz": round(1 / PERIOD),
        "scope": "Repeated conditions on the same layouts. Counts are descriptive and excluded from the primary evaluation.",
        "alignment": "Match both table edges to the first training frame before the original policy. A rejected match stops before any command.",
        "method": (
            "Shift the original RGB frame one pixel to the right with replicated border. "
            "Run raw and aligned commands. Independently replay each command at every solver step and compare every recorded pose. "
            "First contact uses positive normal load. Peak forces are solver loads, not measured hardware limits. "
            "Vertical depth is meaningful only with nonnegative wall clearance."
            if mode == "pixel"
            else "Re-render with one camera extrinsic changed per trial, retaining nominal calibration for detection. "
            "Roll, pitch and yaw rotate about the nominal optical forward, right and up axes by +/-0.2 deg. "
            "Translations are +/-2 and +/-5 mm along each world axis. No image warp is used for the perturbation."
        ),
    }


def signature(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def check(mode, data):
    rows = data["rows"]
    require(data["method"] == recipe(mode), "wrong diagnostic method")
    require(
        data["checkpoint_sha256"]
        == digest(POLICY)
        == read(OUT / "summary.json")["checkpoint_sha256"],
        "checkpoint mismatch",
    )
    require(data["reference_sha256"] == digest(REFERENCE), "reference image changed")
    require(data["rows_sha256"] == signature(rows), "diagnostic rows changed")
    actual = [
        (r["seed"],) if mode == "pixel" else (r["seed"], r["axis"], r["amount"])
        for r in rows
    ]
    require(actual == cases(mode), "missing or duplicate diagnostic condition")
    require(data["summary"] == summary(mode, rows), "incorrect diagnostic summary")
    for row in rows:
        for key in VIEWS:
            r = row[key]
            require(
                r["seed"] == row["seed"] and r["success"] is (r["reason"] == "success"),
                "inconsistent outcome",
            )
            if r["reason"] == "vision":
                require(
                    "action_sha256" not in r
                    and r["stage"] in ("detection", "registration"),
                    "vision rejection after motion",
                )
    if mode == "pixel":
        for key, file, label in [
            ("raw", "sensitivity.json", "pixel"),
            ("aligned", "trials.json", "bc"),
        ]:
            prior = {r["seed"]: r for r in read(OUT / file) if r["mode"] == label}
            for row in rows:
                r = row[key]
                expected = prior[row["seed"]]
                require(
                    all(
                        r[k] == v
                        for k, v in expected.items()
                        if k not in ("mode", "sha256", "initial_rgb_sha256")
                    ),
                    "prior trial mismatch",
                )
                if key == "aligned":
                    require(
                        r["action_sha256"] == row["nominal_action_sha256"]
                        and r["detection_xy_m"] == row["nominal_detection_xy_m"]
                        and r["detected_shift_px"] == [1, 0],
                        "inexact correction",
                    )
                else:
                    require(
                        r["initial_rgb_sha256"] == expected["initial_rgb_sha256"],
                        "pixel shift mismatch",
                    )
    return data["summary"]


def run(mode, jobs, *, replay=False):
    sha = digest(POLICY)
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(worker, cases(mode)))
    report = {
        "checkpoint_sha256": sha,
        "reference_sha256": digest(REFERENCE),
        "method": recipe(mode),
        "rows_sha256": signature(rows),
        "rows": rows,
        "summary": summary(mode, rows),
    }
    check(mode, report)
    path = PATHS[mode]
    if replay:
        require(report == read(path), f"{mode} replay differs from saved records")
        return report["summary"]
    temp = path.with_suffix(".json.tmp")
    write_json(temp, report)
    temp.replace(path)
    return report["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", choices=("pixel", "pose", "all"), nargs="?", default="all"
    )
    parser.add_argument("--jobs", type=int, default=8)
    method = parser.add_mutually_exclusive_group()
    method.add_argument(
        "--check",
        action="store_true",
        help="check saved records without starting MuJoCo rendering",
    )
    method.add_argument(
        "--replay",
        action="store_true",
        help="rerun the selected diagnostics and compare without writing",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        for mode in PATHS if args.experiment == "all" else (args.experiment,):
            result = (
                check(mode, read(PATHS[mode]))
                if args.check
                else run(mode, args.jobs, replay=args.replay)
            )
            print(mode, {k: result[k] for k in VIEWS}, flush=True)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"diagnostic error: {exc}\n")


if __name__ == "__main__":
    main()
