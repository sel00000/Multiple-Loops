"""Collect and learn in one MuJoCo session, without an offline dataset or checkpoint."""

import csv
import json
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import torch

from .carrier import Carrier
from .control import Arm, expert
from .dual import grasp_receiver, support_command
from .episodes import DEFAULT_STEPS, SCHEMA, Episode, Score, metadata, write_json
from .learning import DEVICE
from .live_learning import BLOCK, LR, Learner
from .live_model import E, H, intervention_rows
from .live_policy import LivePolicy
from .opendm import encode_image
from .remote import HOST, UMI, Bridge
from .scene import DT
from .sensors import Camera, Projection


def hold(arm, obs):
    return "hold", np.r_[obs.state[:6], arm.data.ctrl[6] / 255.0]


class LiveAuthority:
    """Explicit hand-back, unlike operate's one-way transfer to manual control."""

    def __init__(self, umi, policy):
        self.umi, self.policy = umi, policy
        self.automatic = self.replay = False
        self.clutches = 0
        self.end = None
        self.umi.fault("waiting_for_clutch")

    def drain(self, events, obs):
        changed = False
        while not events.empty() and self.end is None:
            packet = events.get()
            self.replay |= bool(packet.get("replay"))
            event = packet.get("event", "pose")
            if event == "status":
                continue
            changed = True
            self.policy.cancel()
            self.automatic = False
            if event == "pose":
                active = self.umi.active
                self.umi.accept(packet, obs, time.time())
                self.clutches += int(not active and self.umi.active)
            elif event == "stop":
                self.umi.fault(event)
                self.end = event
            elif event in ("success", "failure", "resume"):
                # Apply the same sequence/timestamp checks as a clutch release.
                released = self.umi.armed and not self.umi.active
                self.umi.accept({**packet, "enable": False}, obs, time.time())
                if self.umi.armed:
                    if event == "resume":
                        self.automatic = released and not self.replay
                        if not self.automatic:
                            self.umi.fault("release_before_resume")
                    else:
                        self.end = event
            else:
                self.umi.fault("disconnected" if event == "disconnected" else "hold")
                if event == "disconnected":
                    self.umi.seq = -1
        return changed

    def command(self, arm, obs, events):
        self.drain(events, obs)
        try:
            if self.automatic:
                proposal = self.policy.command(arm, obs)
                # A new pose or clutch event during inference cancels even the first command.
                if not self.drain(events, obs):
                    return proposal
            if self.end is None:
                command = self.umi.command(arm, obs, time.time())
                if command is not None:
                    return "human", command
        except ValueError as exc:
            self.automatic = False
            self.policy.cancel()
            self.umi.fault(str(exc))
        return hold(arm, obs)


def commanded_pose(arm, action):
    """Forward kinematics at the pre-step mount pose, including carrier motion."""
    solver = getattr(arm, "solver", arm)
    p = solver.command_tcp(action)
    rot = solver.scratch.site_xmat[solver.site].reshape(3, 3).copy()
    if solver is not arm:
        mount = arm.data.body("mount_1")
        r = mount.xmat.reshape(3, 3)
        p, rot = mount.xpos + r @ p, r @ rot
    return p, rot


def scripted_command(arm, planner):
    _, command = next(planner)
    if isinstance(arm, Carrier):
        target = arm.solver.scratch.site("pinch").xpos.copy()
        command = np.r_[arm.ik(target), command[-1]]
    return "scripted", command


def feedback(server, auth, obs, tick, phase, index, snapshot, grip, outcome):
    server.feedback = (
        json.dumps(
            {
                "index": index,
                "tick": tick,
                "phase": phase,
                "reason": "automatic" if auth.automatic else auth.umi.reason,
                "grip_command": float(grip),
                "score": outcome,
                "updates": snapshot.updates if snapshot else 0,
                "loss": snapshot.loss if snapshot else None,
                "state": obs.state.tolist(),
                "tcp": obs.tcp.tolist(),
                "jpeg": encode_image(obs.rgb, "JPEG"),
            }
        )
        + "\n"
    ).encode()


def collect(args, number, arm, camera, policy, learner, umi, server, window):
    index = args.start + number
    if args.dual:
        arm.reset(index, "train")
    else:
        arm.reset("train", index)
    policy.reset(camera.calibration, index)
    auth = LiveAuthority(umi, policy)
    meta = metadata(arm, "train", index, args.operator, camera)
    meta.update(dual=args.dual, number=number)
    ep, score = Episode(meta), Score(arm)
    abort, active, segment = None, 0, 0
    takeover = args.takeover_at if number == args.demos else None
    scripted = server is None and (number < args.demos or learner.latest() is None)
    try:
        if args.dual:
            initial = camera.read(0.0)
            source, target = Projection(camera.calibration).anchors(initial.rgb, initial.depth)
            support = grasp_receiver(arm, target, camera)
            if scripted or takeover is not None:
                arm.solver.start, arm.solver.goal = np.r_[source, 0.12], np.r_[target, 0.12]
        if scripted or takeover is not None:
            planner = expert(getattr(arm, "solver", arm))
        for i in range(args.steps):
            started = time.monotonic()
            if window and not window.is_running():
                auth.end = "stop"
                break
            obs = camera.read(i * DT)
            policy.observe_scene(obs)
            control_obs = replace(obs, time=active * DT)
            snap = learner.latest()
            if server:
                phase, action = auth.command(arm, control_obs, server.events)
            elif scripted or takeover is not None and i >= takeover:
                policy.cancel()
                phase, action = scripted_command(arm, planner)
            else:
                if takeover is not None:
                    next(planner)  # Align the future correction with the active tick.
                phase, action = policy.command(arm, control_obs)
            target_tcp, target_rotation = commanded_pose(arm, action)
            extra = {}
            if args.dual:
                right = support_command(arm, support, active)
                arm.step([action, right])
                extra["support_action"] = right
            else:
                arm.step(action)
            score.update(arm)
            if ep.rows and (
                phase != ep.rows[-1]["phase"] or auth.clutches != ep.rows[-1]["clutch"]
            ):
                segment += 1
            ep.append(
                obs,
                action,
                phase,
                target_tcp,
                target_rotation=target_rotation,
                active_tick=active,
                segment=segment,
                clutch=auth.clutches,
                version=policy.version if phase == "live" else 0,
                query=len(policy.queries) - 1 if phase == "live" else -1,
                refined=phase == "live" and active in policy.refined,
                umi=umi.sample if phase == "human" else np.zeros(10),
                **extra,
            )
            active += int(phase != "hold")
            if args.dual and not arm.bilateral(1, "B"):
                abort = "lost_receiver"
                break
            if server:
                feedback(
                    server, auth, obs, i, phase, index, snap, action[-1], score.result()["reason"]
                )
            if window:
                window.sync()
            if auth.end:
                break
            if not args.fast:
                time.sleep(max(0, DT - (time.monotonic() - started)))
    except ValueError as exc:
        abort = str(exc)
    except KeyboardInterrupt:
        auth.end = "stop"
    if not score.trace:
        score.update(arm)
    if arm.data.warning.number.any() or (args.dual and arm.unexpected):
        abort = abort or "unplanned_contact_or_warning"
    if auth.replay:
        meta["source"] = "replay"
    if auth.end == "stop" or (server and auth.end != "success"):
        abort = abort or auth.end or "timeout"
    counts = {
        p: sum(r["phase"] == p for r in ep.rows) for p in ("human", "scripted", "hold", "live")
    }
    versions = sorted({r["version"] for r in ep.rows if r["version"]})
    used = Counter(r["query"] for r in ep.rows)
    for index, query in enumerate(policy.queries):
        query["used_ticks"] = used[index]
    meta.update(
        steps=len(ep.rows),
        active_ticks=active,
        counts=counts,
        versions=versions,
        refined_ticks=sum(r["refined"] for r in ep.rows),
        queries=policy.queries,
        outcome=score.result(abort),
        end_event=auth.end,
    )
    return ep, score


def validate_args(args):
    if args.dual and args.gravity != "zero":
        raise ValueError("--dual requires --gravity zero")
    if args.operator == "umi" and (
        args.fast or args.demos is not None or args.takeover_at is not None
    ):
        raise ValueError("--fast, --demos and --takeover-at require --operator scripted")
    if args.steps is None:
        args.steps = 600 if args.operator == "umi" else DEFAULT_STEPS
    if args.demos is None:
        args.demos = args.autonorm + 2
    if min(args.steps, args.episodes, args.batch, args.autonorm) < 1 or args.start < 0:
        raise ValueError("invalid number of episodes, steps, batch, autonorm or start")
    if args.operator == "scripted":
        if args.steps > DEFAULT_STEPS or args.demos < args.autonorm:
            raise ValueError("scripted runs need demos >= autonorm and steps <= 89")
        if args.takeover_at is not None and not (
            0 < args.takeover_at < args.steps and args.demos < args.episodes
        ):
            raise ValueError("takeover needs a policy episode and a tick inside it")


def run(args):
    started = time.monotonic()
    validate_args(args)
    directory = args.root / "live" / f"{args.task}-{time.time_ns()}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"live run {directory}", flush=True)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    umi = UMI(calibration)
    device = args.device or DEVICE
    learner = Learner(args.seed, args.autonorm, args.batch, device)
    policy = LivePolicy(args.seed, learner.latest, args.release_profile)
    info = {
        "task": args.task,
        "schema": SCHEMA,
        "policy": "live",
        "gravity": args.gravity,
        "dual": args.dual,
        "release_profile": args.release_profile,
        "source": args.operator,
        "seed": args.seed,
        "batch": args.batch,
        "autonorm": args.autonorm,
        "lr": LR,
        "block": BLOCK,
        "horizon": H,
        "execute": E,
        "action_frame": "fixture",
        "dt": DT,
        "device": device,
        "init": "random",
        "initial_rows": 0,
        "paced": not args.fast,
        "tracker_calibration": calibration,
        "start": args.start,
    }
    if args.operator == "scripted":
        info.update(demos=args.demos, takeover_at=args.takeover_at)
    reports, queries = [], []
    arm = Carrier(args.task) if args.dual else Arm(args.task, args.gravity)
    if not args.dual:
        arm.reset("train", args.start)
    viewer = nullcontext()
    if not args.headless:
        from .earth_task import native

        viewer = native(arm.model, arm.data)
    camera = Camera(arm)
    try:
        bridge = Bridge(args.port) if args.operator == "umi" else nullcontext()
        with viewer as window, bridge as server, learner:
            if window:
                window.opt.geomgroup[3:5] = 0
                window.cam.lookat[:] = [0.65, 0, 0.22]
                window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.45, 140, -30
            if server:
                print(f"UMI {HOST}:{server.server_address[1]} | waiting for clutch", flush=True)
            for n in range(args.episodes):
                ep, score = collect(args, n, arm, camera, policy, learner, umi, server, window)
                meta = ep.meta
                queries.extend({"episode": n, **q} for q in meta["queries"])
                rows = intervention_rows(ep, policy.frame, args.operator)
                meta["new_rows"] = len(rows[0]) if rows else 0
                meta["elapsed_s"] = time.monotonic() - started
                path = directory / f"episode_{n:04d}"
                if len(ep.rows) >= 2:
                    ep.save(path, score)
                else:
                    write_json(path / "episode.json", meta)
                if rows:
                    learner.add(rows)
                    if policy.profile:
                        ticks = [
                            r["active_tick"] for r in ep.rows if r["phase"] in ("human", "scripted")
                        ]
                        policy.profile.add(ticks, rows[2][:, 0].numpy())
                snap = learner.latest()
                report = {
                    k: meta[k]
                    for k in (
                        "index",
                        "steps",
                        "counts",
                        "active_ticks",
                        "versions",
                        "refined_ticks",
                        "outcome",
                        "elapsed_s",
                        "new_rows",
                        "source",
                        "end_event",
                    )
                }
                report.update(updates=snap.updates if snap else 0, loss=snap.loss if snap else None)
                reports.append(report)
                print(
                    f"{n + 1}/{args.episodes}",
                    report["outcome"]["reason"],
                    report["counts"],
                    f"rows +{report['new_rows']} | updates {report['updates']} | "
                    f"used {len(report['versions'])} versions | {report['elapsed_s']:.2f}s",
                    flush=True,
                )
                if meta["end_event"] == "stop":
                    break
    finally:
        camera.close()
    snap = learner.latest()
    lengths = [r["active_ticks"] for r in reports if r["new_rows"]]
    info.update(
        updates=snap.updates if snap else 0,
        rows=sum(r["new_rows"] for r in reports),
        steps=int(np.median(lengths)) if lengths else DEFAULT_STEPS,
        wall_s=time.monotonic() - started,
        loss=snap.loss if snap else None,
    )
    if snap:
        path = directory / "live.pt"
        targets = policy.profile.targets if policy.profile else {}
        ckpt = {
            "info": info,
            "state_dict": snap.weights,
            "profile": {k: v.tolist() for k, v in targets.items()},
        }
        torch.save(ckpt, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(f"checkpoint {path} | updates {snap.updates} | loss {snap.loss:.5g}")
    else:
        print("no checkpoint: insufficient successful intervention episodes for normalization")
    write_json(directory / "session.json", {"info": info, "episodes": reports})
    if queries:
        with (directory / "queries.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(queries[0]))
            writer.writeheader()
            writer.writerows(queries)
    return directory
