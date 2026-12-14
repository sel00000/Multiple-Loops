"""Single-operator, loopback UMI bridge. Commands are for the MuJoCo arm only."""

import json
import socket
import socketserver
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from scipy.spatial.transform import Rotation

from .control import Arm
from .episodes import DEFAULT_STEPS, Episode, Score, metadata, write_json
from .opendm import encode_image
from .policies import load_policy
from .scene import DT
from .sensors import Camera

MAX_AGE = 0.25
HOST = "127.0.0.1"


def orientation(q):
    quat = np.asarray(q, dtype=float)
    if quat.shape != (4,) or not 0.98 <= np.linalg.norm(quat) <= 1.02:
        raise ValueError("invalid quaternion")
    return Rotation.from_quat(quat).as_matrix()


class UMI:
    """Clutch relative poses into the arm base frame, with explicit rearming after a fault."""

    def __init__(self, calibration):
        self.frame = orientation(calibration.get("base_from_tracker_xyzw", [0, 0, 0, 1]))
        self.scale = float(calibration.get("scale", 1.0))
        self.open_m = float(calibration.get("width_open_m", 0.085))
        self.closed_m = float(calibration.get("width_closed_m", 0.0))
        if not (0 < self.scale <= 2 and 0 <= self.closed_m < self.open_m <= 0.2):
            raise ValueError("invalid UMI calibration")
        self.seq = -1
        self.stamp = -np.inf
        self.fault("waiting_for_clutch")

    def fault(self, reason):
        self.reason = reason
        self.armed = False
        self.active = False
        self.sample = None

    def accept(self, msg, obs, now):
        try:
            seq, stamp = msg["seq"], float(msg["stamp"])
            if (
                type(seq) is not int
                or seq <= self.seq
                or stamp <= self.stamp
                or not -0.025 <= now - stamp <= MAX_AGE
            ):
                raise ValueError("stale_or_out_of_order")
            if self.active and stamp - self.stamp > MAX_AGE:
                self.fault("tracking_timeout")
            self.seq, self.stamp = seq, stamp
            if msg.get("enable") is False:
                self.fault("clutch_released")
                self.armed = True
                return
            if not self.armed or msg.get("enable") is not True or msg.get("tracked") is not True:
                raise ValueError("tracking_or_clutch")
            p = np.asarray(msg["position_m"], dtype=float)
            q = orientation(msg["quaternion_xyzw"])
            width = float(msg["width_m"])
            if (
                p.shape != (3,)
                or not np.isfinite(p).all()
                or not self.closed_m <= width <= self.open_m
            ):
                raise ValueError("invalid_pose_or_width")
            if not self.active:
                self.p0, self.q0 = p, q
                self.t0, self.r0 = obs.tcp.copy(), obs.rotation.copy()
            self.target = self.t0 + self.scale * (self.frame @ (p - self.p0))
            self.rotation = self.frame @ q @ self.q0.T @ self.frame.T @ self.r0
            self.grip = (self.open_m - width) / (self.open_m - self.closed_m)
            if not np.all(
                (self.target >= [0.34, -0.4, 0.115]) & (self.target <= [0.86, 0.4, 0.60])
            ):
                raise ValueError("workspace")
            self.sample = np.r_[seq, stamp, p, msg["quaternion_xyzw"], width].astype(float)
            self.active, self.reason = True, "manual"
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.fault(str(exc))

    def command(self, arm, obs, now):
        if self.active and now - self.stamp > MAX_AGE:
            self.fault("tracking_timeout")
        if not self.active:
            return None
        delta = self.target - obs.tcp
        angle = Rotation.from_matrix(self.rotation @ obs.rotation.T).as_rotvec()
        # Per-control-tick translation, rotation and jaw setpoint limits.
        target = obs.tcp + delta / max(1.0, np.linalg.norm(delta) / 0.04)
        rot = Rotation.from_rotvec(angle / max(1.0, np.linalg.norm(angle) / 0.15)).as_matrix()
        last = arm.data.ctrl[6] / 255.0
        grip = np.clip(self.grip, last - 0.30, last + 0.30)
        return np.r_[arm.ik(target, rot @ obs.rotation), grip]


class Receiver(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(1.0)
        try:
            while not self.server.closing.is_set() and (line := self.rfile.readline(4097)):
                if len(line) > 4096 or not line.endswith(b"\n"):
                    break
                packet = json.loads(line)
                if not isinstance(packet, dict):
                    break
                self.server.events.put(packet)
                self.wfile.write(self.server.feedback)
        except (OSError, ValueError, RecursionError):
            pass
        finally:
            self.server.events.put({"event": "disconnected"})


class Bridge(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, port):
        super().__init__((HOST, port), Receiver)
        self.closing = threading.Event()
        self.events = SimpleQueue()
        self.feedback = b"{}\n"

    def __enter__(self):
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *args):
        self.closing.set()
        self.shutdown()
        self.server_close()


class Authority:
    """Manual traffic permanently cancels the current autonomous rollout."""

    def __init__(self, policy, umi, reason):
        self.policy, self.umi = policy, umi
        self.reason = reason
        self.stopped = False
        self.replay = False

    def drain(self, events, obs):
        while not events.empty():
            packet = events.get()
            if packet.get("event") == "status":
                continue
            self.policy = None
            self.replay |= bool(packet.get("replay"))
            event = packet.get("event", "pose")
            if self.stopped:
                continue
            if event == "stop":
                self.stopped = True
                self.umi.fault("stop")
            elif event == "pose" and not self.stopped:
                self.umi.accept(packet, obs, time.time())
            else:
                self.umi.fault("disconnected" if event == "disconnected" else "hold")
                if event == "disconnected":
                    self.umi.seq = -1
            self.reason = self.umi.reason

    def tick(self, arm, obs, events):
        self.drain(events, obs)
        try:
            if self.policy is not None:
                # An intervention received during a network/model call invalidates its result.
                phase, command = self.policy.command(arm, obs)
                self.drain(events, obs)
                if self.policy is not None:
                    arm.step(command)
                    return phase, command
            command = self.umi.command(arm, obs, time.time())
            self.reason = self.umi.reason
            if command is not None:
                arm.step(command)
                return "human", command
        except (TimeoutError, OSError, ValueError, RuntimeError) as exc:
            self.policy = None
            self.umi.fault(str(exc))
            self.reason = self.umi.reason
        # Freeze arm setpoints at measured angles, retain grip even if holding a load.
        command = np.r_[obs.state[:6], arm.data.ctrl[6] / 255.0]
        arm.step(command)
        return "hold", command


def choose(args, obs, camera):
    if args.policy == "manual":
        return None, "manual_requested"
    from .operate import decide

    try:
        decision = decide(args, obs.rgb)
        if not decision["allowed"]:
            return None, decision["reason"]
        if getattr(args, "apriltag", False):
            from .apriltag import acquire, check

            tags, *_ = acquire(camera.arm)
            check(tags, pair=False)
            camera.calibration = dict(camera.calibration, apriltag=tags)
        policy = load_policy(args, args.task)
        policy.reset(camera.calibration, args.index)
        return policy, "automatic"
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        return None, f"policy_unavailable: {exc}"


def operate(args):
    arm = Arm(args.task, gravity=args.gravity)
    arm.reset("train", args.index)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    umi = UMI(calibration)
    camera = Camera(arm)
    score = Score(arm)
    auto_count = human_count = 0
    run_id = str(time.time_ns())
    try:
        policy, reason = choose(args, camera.read(0.0), camera)
        auth = Authority(policy, umi, reason)
        auto_limit = getattr(policy, "info", {}).get("steps", DEFAULT_STEPS)
        meta = metadata(arm, "train", args.index, "human", camera)
        meta.update(
            request=args.prompt,
            route=reason,
            tracker_calibration=calibration,
            requested_policy=args.policy,
            policy_info=policy.provenance if policy else None,
        )
        ep = Episode(meta)
        viewer = nullcontext()
        if not args.headless:
            from .earth_task import native

            viewer = native(arm.model, arm.data)
        with viewer as window, Bridge(args.port) as server:
            if window:
                window.opt.geomgroup[3:5] = 0
                window.cam.lookat[:] = [0.55, 0, 0.22]
                window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.25, 140.0, -30.0
            print(f"{reason} | UMI {HOST}:{args.port}", flush=True)
            last = None
            for i in range(args.steps):
                if window and not window.is_running():
                    break
                start = time.monotonic()
                obs = camera.read(i * DT)
                phase, action = auth.tick(arm, obs, server.events)
                score.update(arm)
                auto_count += phase not in ("hold", "human")
                human_count += phase == "human"
                if auto_count + human_count:
                    raw = umi.sample if phase == "human" else np.zeros(10)
                    ep.append(
                        obs, action, phase, arm.command_tcp(action), umi=raw, status=auth.reason
                    )
                if (phase, auth.reason) != last:
                    last = (phase, auth.reason)
                    print(i, *last, flush=True)
                server.feedback = (
                    json.dumps(
                        {
                            "phase": phase,
                            "reason": auth.reason,
                            "tick": i,
                            "index": args.index,
                            "score": score.result()["reason"],
                            "grip_command": float(action[-1]),
                            "updates": 0,
                            "state": obs.state.tolist(),
                            "tcp": obs.tcp.tolist(),
                            "jpeg": encode_image(obs.rgb, "JPEG"),
                        }
                    )
                    + "\n"
                ).encode()
                if window:
                    if camera.calibration.get("apriltag"):
                        from .apriltag import viewer_tags

                        viewer_tags(window, arm.data, False)
                    window.sync()
                if auth.stopped or (auth.policy and auto_count >= auto_limit):
                    break
                time.sleep(max(0.0, DT - (time.monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
    if not score.trace:
        return
    outcome = score.result()
    if auth.replay:
        meta["source"] = "replay"
    elif auto_count:
        meta["source"] = "mixed" if human_count else args.policy
    meta.update(
        outcome=outcome,
        steps=len(ep.rows),
        automatic_ticks=auto_count,
        human_ticks=human_count,
        final_status=auth.reason,
    )
    if len(ep.rows) >= 2:
        score.trace = score.trace[-len(ep.rows) :]
        path = args.root / "train" / args.task / f"{meta['source']}_{run_id}"
        ep.save(path, score)
        print(path)
    write_json(args.root / "sessions" / f"{run_id}.json", meta)
    print(outcome)


def send(packets, port):
    """Stream a recorded packet sequence for integration checks, never human data."""
    with (
        Path(packets).open() as src,
        socket.create_connection((HOST, port), timeout=2.0) as conn,
        conn.makefile("rb") as reply,
    ):
        for seq, line in enumerate(src):
            data = json.loads(line)
            data.update(seq=seq, stamp=time.time(), replay=True)
            conn.sendall((json.dumps(data) + "\n").encode())
            result = json.loads(reply.readline())
            print(seq, result.get("phase"), result.get("reason"))
            if data.get("event") == "stop":
                break
            time.sleep(DT)
