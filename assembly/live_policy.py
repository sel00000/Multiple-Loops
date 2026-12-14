"""Policy-query boundary for the live actor and for frozen evaluation."""

import time
from collections import defaultdict, deque

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .control import DOWN
from .episodes import SCHEMA, digest
from .learning import FixtureFrame
from .live_model import E, H, LiveModel, features, image
from .scene import DT
from .sensors import Projection


class ContactProfile:
    """Optional time-aligned refinement fitted only on this session's eligible targets."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.targets = {}

    def add(self, ticks, targets):
        for tick, value in zip(ticks, targets, strict=True):
            samples = self.samples[tick]
            samples.append(value.copy())
            if len(samples) < 3:
                continue
            centre = np.median(samples, axis=0)
            deviation = np.median(np.abs(samples - centre), axis=0)
            if (
                abs(centre[0]) <= 0.003
                and min(abs(centre[1]), abs(1 - centre[1])) <= 0.01
                and np.all(deviation <= [0.003, 0.02, 0.003, 0.02, 0.02, 0.02, 0.08])
            ):
                self.targets[tick] = centre
            else:
                self.targets.pop(tick, None)

    def refine(self, frame, tick, action):
        centre = self.targets.get(tick)
        if centre is not None:
            delta = frame.decode(action[:3]) - frame.decode(centre[:3])
            if (
                np.linalg.norm(delta[:2]) <= 0.018
                and abs(delta[2]) <= 0.035
                and np.linalg.norm(action[3:6] - centre[3:6]) <= 0.1
            ):
                return centre
        return action


class LivePolicy:
    name = "live"

    def __init__(self, seed, latest=None, release_profile=False):
        with torch.random.fork_rng(devices=[]):
            self.model = LiveModel().eval()
        self.seed, self.latest = seed, latest
        self.profile = ContactProfile() if release_profile else None
        self.version = 0
        self.queue = deque()

    @classmethod
    def load(cls, path, task, gravity, release_profile=False):
        if path is None:
            raise ValueError("specify --checkpoint from a completed live session")
        if path.is_dir():
            path = path / "live.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        info = ckpt["info"]
        expected = (SCHEMA, "live", task, gravity, H, E, "fixture", DT)
        keys = ("schema", "policy", "task", "gravity", "horizon", "execute", "action_frame", "dt")
        if tuple(info.get(k) for k in keys) != expected or info.get("updates", 0) <= 0:
            raise ValueError("incompatible live checkpoint, task or gravity")
        actor = cls(info["seed"], release_profile=release_profile)
        if actor.profile:
            if gravity != "zero" or not ckpt.get("profile"):
                raise ValueError("missing online zero-g contact profile")
            actor.profile.targets = {k: np.asarray(v) for k, v in ckpt["profile"].items()}
        actor.model.load_state_dict(ckpt["state_dict"])
        actor.info, actor.version = info, info["updates"]
        actor.provenance = {
            "checkpoint_sha256": digest(path),
            "release_profile": release_profile,
            **{k: info[k] for k in ("policy", "source", "updates", "gravity", "dual", "seed")},
        }
        return actor

    def reset(self, calibration, index):
        self.projection = Projection(calibration)
        self.frame = None
        self.generator = torch.Generator().manual_seed(self.seed + index)
        self.queries = []
        self.refined_ticks = []
        self.cancel()

    def cancel(self):
        self.queue.clear()

    def observe_scene(self, obs):
        if self.frame is None:
            self.frame = FixtureFrame(self.projection.anchors(obs.rgb, obs.depth))

    def command(self, arm, obs):
        if not self.queue:
            self.observe_scene(obs)
            stamp = time.monotonic()
            age = None
            if self.latest:
                snapshot = self.latest()
                if snapshot is None:
                    raise ValueError("waiting_for_training")
                age = (time.monotonic() - snapshot.published) * 1000
                if self.version != snapshot.updates:
                    self.model.load_state_dict(snapshot.weights)
                    self.version = snapshot.updates
            if not self.version:
                raise ValueError("waiting_for_training")
            state = features(self.frame, obs.tcp, obs.rotation, obs.state, obs.time)
            chunks = self.model.sample(image(obs.rgb), state, self.generator)
            self.refined = []
            try:
                self.queue.extend(self.select(arm, obs, chunks))
            finally:
                self.queries.append(
                    {
                        "active_tick": round(obs.time / DT),
                        "version": self.version,
                        "age_ms": age,
                        "ms": (time.monotonic() - stamp) * 1000,
                        "accepted": bool(self.queue),
                    }
                )
        tick = round(obs.time / DT)
        if tick in self.refined:
            self.refined_ticks.append(tick)
        return self.name, self.queue.popleft()

    def select(self, arm, obs, chunks):
        """Use the reference acceleration test in A0912 joint and closure units."""
        model = getattr(arm, "solver", arm).model
        bounds = np.vstack([model.jnt_range[:6], [0, 1]])
        start = np.r_[arm.data.ctrl[:6], arm.data.ctrl[6] / 255]
        velocity = np.r_[obs.velocity, 0.0]
        step = np.array([0.35] * 6 + [0.30])
        limits = np.array([20.0] * 6 + [30.0])
        for chunk in chunks:
            if not np.isfinite(chunk).all():
                continue
            prev, rotation = obs.tcp, obs.rotation
            candidates, refined = [], []
            for j, a in enumerate(chunk):
                if self.profile:
                    tick = round(obs.time / DT) + j
                    correction = self.profile.refine(self.frame, tick, a)
                    if correction is not a:
                        refined.append(tick)
                        a = correction
                target = self.frame.decode(a[:3])
                rot = Rotation.from_rotvec(a[3:6]).as_matrix() @ DOWN
                if (
                    np.any(target < [0.34, -0.4, 0.115])
                    or np.any(target > [0.86, 0.4, 0.60])
                    or np.linalg.norm(target - prev) > 0.04
                    or Rotation.from_matrix(rot @ rotation.T).magnitude() > 0.15
                ):
                    break
                try:
                    q = arm.ik(target, rot)
                except ValueError:
                    break
                candidates.append(np.r_[q, np.clip(a[-1], 0, 1)])
                prev, rotation = target, rot
            if len(candidates) == E:
                chosen = np.asarray(candidates)
                if not np.isfinite(chosen).all() or np.any(
                    (chosen < bounds[:, 0]) | (chosen > bounds[:, 1])
                ):
                    continue
                v = np.diff(np.vstack([start, chosen]), axis=0) / DT
                acc = np.diff(np.vstack([velocity, v]), axis=0) / DT
                if np.all(abs(v) * DT <= step) and np.all(abs(acc) <= limits):
                    self.refined = refined
                    return chosen
        raise ValueError("live_chunk_rejected")
