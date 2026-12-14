"""Closed-loop policies consume camera and arm measurements only."""

from collections import deque

import numpy as np

from .episodes import SCHEMA, digest
from .sensors import Projection


def load_policy(args, task):
    if args.policy == "validated":
        from copy import copy

        from .experience import recall
        from .learning import DEVICE

        skill = recall(args.root, task)
        if args.checkpoint is not None or skill["device"] != DEVICE or args.gravity != "earth":
            raise ValueError("use the validated weights, table and inference device")
        chosen = copy(args)
        chosen.policy = skill["policy"]
        actor = load_policy(chosen, task)
        actor.provenance["validated_policy"] = skill["policy"]
        return actor
    if args.policy in ("grounded", "guided"):
        from copy import copy

        from .grounded import GroundedPolicy, GuidedPolicy
        from .scene import TASKS

        if args.gravity != "earth":
            raise ValueError("grounded checkpoints require the fixed table")
        guide = GroundedPolicy(args.root, task, getattr(args, "prompt", "") or TASKS[task].prompt)
        if args.policy == "grounded":
            return guide
        base = copy(args)
        base.policy = "pocket"
        return GuidedPolicy(load_policy(base, task), guide)
    if args.policy == "live":
        from .live_policy import LivePolicy

        return LivePolicy.load(
            args.checkpoint, task, args.gravity, getattr(args, "release_profile", False)
        )
    if args.policy == "profiled":
        from copy import copy

        from .orbit_policy import ProfilePolicy, ReleaseProfile

        if args.gravity != "zero":
            raise ValueError("The release profile requires a zero-gravity run")
        base = copy(args)
        base.policy = "aligned"
        return ProfilePolicy(load_policy(base, task), ReleaseProfile(args.root, task))
    if args.policy == "opendm":
        if not args.url:
            from .dm05 import DirectPolicy

            return DirectPolicy(
                args.root, task, getattr(args, "prompt", ""), getattr(args, "gravity", "earth")
            )
        from .opendm import OpenDM

        return OpenDM(args.url, task, getattr(args, "prompt", ""))
    import torch

    from .learning import ACT, DEVICE, build_pocket

    base = "pocket" if args.policy == "aligned" else args.policy
    path = args.checkpoint or args.root / "checkpoints"
    if args.checkpoint is None or path.is_dir():
        path = path / f"{base}_{task}.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    info = ckpt["info"]
    if (info["schema"], info["task"], info["policy"]) != (SCHEMA, task, base):
        raise ValueError("checkpoint and requested task/policy do not match")
    if info.get("gravity", "earth") != args.gravity:
        raise ValueError("checkpoint gravity mismatch")
    if base == "pocket":
        model, cls = build_pocket(), PocketPolicy
    else:
        model, cls = ACT(state_dim=15 if info.get("action_frame") == "fixture" else 7), ACTPolicy
    model.load_state_dict(ckpt["state_dict"])
    policy = cls(model.eval().to(DEVICE), info, digest(path))
    policy.name = args.policy
    return policy


class LearnedPolicy:
    def __init__(self, model, info, checksum):
        self.model, self.info = model, info
        self.provenance = {
            "checkpoint_sha256": checksum,
            "source": info["source"],
            "training_gravity": info.get("gravity", "earth"),
            "updates": info["updates"],
            "seed": info["seed"],
        }
        self.name = info["policy"]

    def reset(self, calibration, index):
        import torch

        torch.manual_seed(self.info["seed"] + index)
        self.proj = Projection(calibration)
        self.history = deque(maxlen=2)
        self.queue = deque()
        self.frame = None

    def predict(self, *values):
        import torch

        from .learning import DEVICE

        inputs = [
            torch.as_tensor(np.array(x), dtype=torch.float32, device=DEVICE)[None] for x in values
        ]
        with torch.no_grad():
            if self.name in ("pocket", "aligned"):
                result = self.model.predict_action(dict(zip(("agent_pos", "point_cloud"), inputs)))[
                    "action"
                ]
            else:
                result = self.model(*inputs)
            return result[0].cpu().numpy()


class PocketPolicy(LearnedPolicy):
    def command(self, arm, obs):
        from .learning import FixtureFrame

        if self.frame is None:
            self.frame = FixtureFrame(self.proj.anchors(obs.rgb, obs.depth))
        features = self.frame.features(obs.tcp, obs.state[-1], obs.time)
        self.history.append((features, self.proj.cloud(obs.depth)))
        if len(self.history) == 1:
            self.history.append(self.history[0])
        if not self.queue:
            self.queue.extend(self.predict(*zip(*self.history)))
        pred = self.queue.popleft()
        xyz = self.frame.decode(pred[:3])
        self.proposed_tcp = xyz.copy()
        if self.name == "aligned" and xyz[2] < 0.26:
            # Optional precision layer uses measured RGB-D centres, never simulator poses.
            for centre in (self.frame.a, self.frame.a + self.frame.span):
                if np.linalg.norm(xyz[:2] - centre) < 0.010:
                    xyz[:2] = centre
                    break
        return self.name, np.r_[arm.ik(xyz), np.clip(pred[3], 0.0, 1.0)]


class ACTPolicy(LearnedPolicy):
    def command(self, arm, obs):
        from scipy.spatial.transform import Rotation

        from .control import DOWN
        from .learning import HORIZON, FixtureFrame, act_features, act_images

        state = obs.state
        if self.info.get("action_frame") == "fixture":
            if self.frame is None:
                self.frame = FixtureFrame(self.proj.anchors(obs.rgb, obs.depth))
            state = act_features(self.frame, obs.tcp, obs.state[-1], obs.time, obs.rotation)
        self.queue.append(self.predict(act_images(obs.rgb), state))
        if len(self.queue) > HORIZON:
            self.queue.popleft()
        # Combine predictions aimed at this specific tick, weighting fresher chunks more.
        targets = [chunk[age] for age, chunk in enumerate(reversed(self.queue))]
        action = np.average(targets, axis=0, weights=np.exp(-0.25 * np.arange(len(targets))))
        action[-1] = np.clip(action[-1], 0.0, 1.0)
        if self.frame is not None:
            target = self.frame.decode(action[:3])
            rotation = Rotation.from_rotvec(action[3:6]).as_matrix() @ DOWN
            return self.name, np.r_[arm.ik(target, rotation), action[-1]]
        return self.name, action
