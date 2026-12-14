"""Episode schema, independent scoring, provenance and reusable rollout loop."""

import json
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from .control import Arm, expert
from .scene import DT, GRAVITIES, HEIGHT, ROBOT_XML, ROOT, WIDTH, layout
from .sensors import Camera

SCHEMA = 1
DEFAULT_STEPS = 89
# At 10 Hz, 11 consecutive samples span one full second.
HOLD_SAMPLES = 1 + round(1.0 / DT)


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def digest(path):
    with Path(path).open("rb") as f:
        return sha256(f.read()).hexdigest()


class Score:
    """Only the scorer sees the true payload pose and contacts. Called after each action."""

    def __init__(self, arm):
        m = arm.model
        self.payload = m.body("payload").id
        self.mobile_receiver = bool(m.body("B").jntnum[0])
        self.pads = {m.body(s + "_pad").id for s in ("right", "left")}
        self.deck = m.geom("B_deck").id
        self.grasp = self.lift = self.aligned = self.seated = False
        self.zero_g = arm.gravity == "zero"
        self.contact_steps = self.hold_steps = 0
        self.release_pos = None
        self.stable = 0
        self.height = 0.0
        self.trace = []

    def update(self, arm):
        m, d, task = arm.model, arm.data, arm.task
        touching = set()
        supported = False
        for c in d.contact:
            u, v = c.geom
            if m.body_rootid[m.geom_bodyid[v]] == self.payload:
                u, v = v, u
            if m.body_rootid[m.geom_bodyid[u]] == self.payload:
                touching.add(m.geom_bodyid[v])
                supported |= bool(v == self.deck)
        pos = d.body("payload").xpos
        quat = d.body("payload").xquat
        vel = d.joint("payload_free").qvel
        error = pos - arm.goal
        if self.mobile_receiver:
            # Compare two moving bodies in the receiver frame. Truth is confined to scoring.
            receiver = d.body("B")
            rb = receiver.xmat.reshape(3, 3)
            ra = d.body("payload").xmat.reshape(3, 3)
            error = rb.T @ (pos - receiver.xpos)
            vb = d.joint("receiver_free").qvel
            vel = np.r_[
                rb.T @ (vel[:3] - vb[:3]) - np.cross(vb[3:], error), rb.T @ ra @ vel[3:] - vb[3:]
            ]
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, (rb.T @ ra).ravel())
            pos = error
        xy = float(np.linalg.norm(error[:2]))
        z = float(error[2])
        angle = float(np.rad2deg(2 * np.arccos(np.clip(abs(quat[0]), 0.0, 1.0))))
        bilateral = self.pads.issubset(touching)
        released = not self.pads.intersection(touching) and arm.state[-1] < 0.15
        self.grasp |= bilateral
        self.height = max(self.height, z)
        self.lift |= bilateral and z >= 0.045
        self.aligned |= self.lift and xy < 0.020
        in_pose = self.lift and xy <= task.xy_tol and abs(z) < 0.0015 and angle <= task.angle_deg
        self.seated |= in_pose and supported
        self.speed = float(np.linalg.norm(vel[:3]))
        self.spin = float(np.linalg.norm(vel[3:]))
        still = self.speed < 0.005 and self.spin < 0.08
        clear = arm.tcp[2] > task.pinch_height + 0.055
        # Without a preload, a valid touch can end as soon as the pads unload.
        # Still require real contact in tolerance after lift, never just proximity.
        holding = self.seated and in_pose and released and still
        self.contact_steps = self.contact_steps + 1 if holding and clear and supported else 0
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.lift and released:
            if self.release_pos is None:
                self.release_pos = pos.copy()
        else:
            self.release_pos = None
        stable = holding and clear and (self.zero_g or supported)
        self.stable = self.stable + 1 if stable else 0
        self.trace.append([*pos, *quat, xy, z, angle, bilateral, supported, released])

    def result(self, abort=None):
        _, _, _, _, _, _, _, xy, z, angle, _, _, released = self.trace[-1]
        failed = next(
            (
                reason
                for achieved, reason in [
                    (self.grasp, "no_grasp"),
                    (self.lift, "no_lift"),
                    (self.aligned, "transfer_miss"),
                    (self.seated, "seat_miss"),
                    (released, "release_failed"),
                    (self.stable >= 3, "unstable_or_not_clear"),
                    (not self.zero_g or self.hold_steps >= HOLD_SAMPLES, "short_pose_hold"),
                ]
                if not achieved
            ),
            None,
        )
        result = {
            "success": not (abort or failed),
            "reason": abort or failed or "success",
            "grasp": self.grasp,
            "lift": self.lift,
            "aligned": self.aligned,
            "seated": self.seated,
            "stable_steps": self.stable,
            "max_lift_mm": 1000 * self.height,
            "xy_mm": xy * 1000,
            "z_mm": z * 1000,
            "angle_deg": angle,
        }
        if self.zero_g:
            result.update(
                ground_criterion_success=not abort and self.contact_steps >= 3,
                final_deck_contact=bool(self.trace[-1][11]),
                hold_steps=self.hold_steps,
                final_speed_mm_s=self.speed * 1000,
                final_spin_rad_s=self.spin,
                drift_mm=(
                    float(np.linalg.norm(self.trace[-1][:3] - self.release_pos) * 1000)
                    if self.release_pos is not None
                    else None
                ),
            )
        return result


def metadata(arm, split, index, source, camera):
    return {
        "schema": SCHEMA,
        "task": arm.name,
        "gravity": arm.gravity,
        "gravity_m_s2": arm.model.opt.gravity.tolist(),
        "prompt": arm.task.prompt,
        "spec": asdict(arm.task),
        "split": split,
        "index": index,
        "layout": layout(split, index).tolist(),
        "source": source,
        "dt": DT,
        "mujoco": mj.__version__,
        "model_sha256": digest(ROBOT_XML),
        "scene_sha256": digest(ROOT / "assembly/scene.py"),
        "camera": camera.calibration if camera else None,
    }


class Episode:
    def __init__(self, meta):
        self.meta = meta
        self.rows = []

    def append(self, obs, action, phase, target, **extra):
        self.rows.append(
            {**vars(obs), "action": action, "phase": phase, "target_tcp": target, **extra}
        )

    def save(self, directory, score):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        arrays = {k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        validate(arrays, self.meta)
        np.savez_compressed(directory / "frames.npz", **arrays)
        np.save(directory / "truth.npy", np.asarray(score.trace, np.float64))
        self.meta["frames_sha256"] = digest(directory / "frames.npz")
        write_json(directory / "episode.json", self.meta)


def validate(arrays, meta):
    n = len(arrays["time"])
    if meta["schema"] != SCHEMA or meta["dt"] != DT or n < 2:
        raise ValueError("incompatible schema or episode length")
    # Pre-existing schema 1 recordings are all terrestrial.
    gravity = meta.get("gravity", "earth")
    if gravity not in GRAVITIES or not np.array_equal(
        meta.get("gravity_m_s2", GRAVITIES["earth"]), GRAVITIES[gravity]
    ):
        raise ValueError("inconsistent gravity metadata")
    if not np.array_equal(meta["layout"], layout(meta["split"], meta["index"])):
        raise ValueError("layout does not match split/index")
    shapes = {
        "state": (7,),
        "velocity": (6,),
        "action": (7,),
        "tcp": (3,),
        "rotation": (3, 3),
        "target_tcp": (3,),
        "rgb": (HEIGHT, WIDTH, 3),
        "depth": (HEIGHT, WIDTH),
        "time": (),
        "phase": (),
    }
    for key, shape in shapes.items():
        a = arrays[key]
        if a.shape != (n, *shape) or (key != "phase" and not np.isfinite(a).all()):
            raise ValueError(f"invalid {key}")
    if not meta.get("camera") or meta["camera"]["resolution"] != [HEIGHT, WIDTH]:
        raise ValueError("invalid camera")
    limits = np.array([6.2832, 6.2832, 2.7925, 6.2832, 6.2832, 6.2832])
    if np.any(np.abs(arrays["action"][:, :6]) > limits) or np.any(
        np.abs(arrays["action"][:, :6] - arrays["state"][:, :6]) > 0.35
    ):
        raise ValueError("invalid joint command")
    if (
        arrays["rgb"].dtype != np.uint8
        or (arrays["depth"] <= 0).any()
        or not np.allclose(np.diff(arrays["time"]), DT, atol=1e-6)
        or np.any(np.abs(arrays["action"][:, -1] - 0.5) > 0.5)
    ):
        raise ValueError("invalid observations or commands")


def training_set(root, task, source="expert", gravity=None):
    """Prefer the published LeRobot dataset for experts. Keep human demonstrations separate."""
    if source == "expert" and (Path(root) / "lerobot").exists():
        from .lerobot_data import read_episodes

        yield from read_episodes(Path(root) / "lerobot", task, gravity)
        return
    yield from recordings(root, task, source, gravity)


def recordings(root, task, source="expert", gravity=None):
    """Never load the truth trace. Reject inconsistent IDs and non-training layouts."""
    paths = sorted((Path(root) / "train" / task).glob("*/episode.json"))
    for path in paths:
        meta = json.loads(path.read_text(encoding="utf8"))
        if meta["split"] != "train" or meta["task"] != task:
            raise ValueError(f"unexpected dataset identity in {path}")
        if not meta["outcome"]["success"] or meta["source"] != source:
            continue
        if gravity is not None and meta.get("gravity", "earth") != gravity:
            raise ValueError(f"expected {gravity} gravity in {path}")
        data_path = path.parent / "frames.npz"
        if digest(data_path) != meta["frames_sha256"]:
            raise ValueError(f"corrupted {path}")
        with np.load(data_path, allow_pickle=False) as archive:
            arrays = dict(archive)
        validate(arrays, meta)
        yield path.parent.name, meta, arrays


def rollout(
    arm,
    split,
    index,
    camera=None,
    policy=None,
    directory=None,
    steps=DEFAULT_STEPS,
    viewer=None,
    tags=None,
):
    arm.reset(split, index)
    meta = metadata(arm, split, index, policy.name if policy else "expert", camera)
    score, episode = Score(arm), Episode(meta)
    planner = expert(arm) if policy is None else None
    abort, times = None, []
    tic = time.perf_counter()
    if policy:
        if tags is not None:
            meta["camera"] = dict(camera.calibration, apriltag=tags)
        policy.reset(meta["camera"], index)

    for i in range(steps):
        if viewer and not viewer.is_running():
            abort = "viewer_closed"
            break
        start = time.monotonic()
        obs = camera.read(i * DT) if camera else None
        try:
            if planner is not None:
                phase, action = next(planner)
                target = arm.scratch.site_xpos[arm.site].copy()
            else:
                ts = time.perf_counter()
                phase, action = policy.command(arm, obs)
                times.append((time.perf_counter() - ts) * 1000)
                target = arm.command_tcp(action)
            arm.step(action)
        except StopIteration:
            break
        except (ValueError, TimeoutError, OSError) as exc:
            abort = f"{type(exc).__name__}: {exc}"
            break
        score.update(arm)
        if viewer:
            if tags is not None:
                from .apriltag import viewer_tags

                viewer_tags(viewer, arm.data, False)
            viewer.sync()
            time.sleep(max(0.0, DT - (time.monotonic() - start)))
        if directory:
            episode.append(obs, action, phase, target)
    if policy:
        # Each reset may reuse the policy object and its mutable diagnostic counters.
        meta["policy_info"] = deepcopy(policy.provenance)
    executed_steps = len(score.trace)
    if not score.trace:
        score.update(arm)
    outcome = score.result(abort)
    meta.update(outcome=outcome, steps=executed_steps, wall_s=time.perf_counter() - tic)
    if times:
        meta["command_ms_p50_p95"] = np.percentile(times, [50, 95]).tolist()
    if directory and len(episode.rows) >= 2:
        episode.save(directory, score)
    return meta


def summarize(rows):
    n = len(rows)
    outcomes = [r["outcome"] for r in rows]
    hits = sum(r["success"] for r in outcomes)
    p, z = hits / n, 1.96
    center = p + z * z / (2 * n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    ci = np.clip((center + np.array([-radius, radius])) / (1 + z * z / n), 0.0, 1.0)
    summary = {
        "attempts": n,
        "successes": hits,
        "rate": p,
        "wilson95": ci.tolist(),
        "stages": {
            k: sum(bool(r[k]) for r in outcomes) for k in ["grasp", "lift", "aligned", "seated"]
        },
        "failures": dict(Counter(r["reason"] for r in outcomes if not r["success"])),
        "median_xy_mm": float(np.median([r["xy_mm"] for r in outcomes])),
    }
    if rows[0].get("gravity") == "zero":
        drifts = [r["drift_mm"] for r in outcomes if r["drift_mm"] is not None]
        summary.update(
            ground_criterion_successes=sum(r["ground_criterion_success"] for r in outcomes),
            releases_with_drift=len(drifts),
            median_drift_mm=float(np.median(drifts)) if drifts else None,
        )
    return summary


def experiment(task, split, count, directory=None, policy=None, start=0, gravity="earth"):
    if count < 1:
        raise ValueError("trials must be positive")
    arm = Arm(task, gravity)
    arm.reset(split, start)
    camera = Camera(arm) if directory or policy else None
    rows = []
    try:
        for i in range(start, start + count):
            path = Path(directory) / split / task / f"expert_{i:06d}" if directory else None
            if path and path.exists():
                raise FileExistsError(f"{path} exists, use --start or another output directory")
            limit = getattr(policy, "info", {}).get("steps", DEFAULT_STEPS)
            rows.append(rollout(arm, split, i, camera, policy, path, steps=limit))
            print(task, split, i, rows[-1]["outcome"]["reason"], flush=True)
    finally:
        if camera:
            camera.close()
    return {"summary": summarize(rows), "trials": rows}
