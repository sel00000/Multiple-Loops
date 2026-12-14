"""Optional zero-g contact refinement, learned only from LeRobot training demonstrations."""

import numpy as np

from .episodes import training_set
from .scene import DT


class ReleaseProfile:
    """A contact-window reference, active only after the network reaches the corresponding marker."""

    def __init__(self, root, task):
        samples = []
        self.sha = []
        for _, meta, ep in training_set(root, task, "expert", "zero"):
            samples.append(np.c_[ep["target_tcp"][:, 2], ep["action"][:, 6]])
            self.sha.append(meta["lerobot_sha256"])
            if len(samples) == 1:
                self.phases = ep["phase"]
            elif not np.array_equal(self.phases, ep["phase"]):
                raise ValueError("unaligned expert phases")
        if not samples:
            raise ValueError("missing zero-g contact samples")
        self.profile = np.median(samples, axis=0)

    def apply(self, arm, policy, obs, command):
        i = round(obs.time / DT)
        if i >= len(self.phases):
            return command
        phase = self.phases[i]
        if phase in ("descend", "settle", "grasp", "lift"):
            xy = policy.frame.a
        elif phase in ("insert", "seat", "release", "retreat"):
            xy = policy.frame.a + policy.frame.span
        else:
            return command
        # Require the network's prediction to be close to the measured fixture in XY and Z.
        z, grip = self.profile[i]
        if (
            np.linalg.norm(policy.proposed_tcp[:2] - xy) > 0.018
            or abs(policy.proposed_tcp[2] - z) > 0.035
        ):
            return command
        return np.r_[arm.ik(np.r_[xy, z]), grip]


class ProfilePolicy:
    """Preserve network decisions outside of the near-contact neighborhoods."""

    name = "profiled"

    def __init__(self, policy, profile):
        self.base = policy
        self.profile = profile
        self.info = policy.info
        self.provenance = {**policy.provenance, "release_profile": profile.sha}

    def reset(self, calibration, index):
        self.base.reset(calibration, index)

    def command(self, arm, obs):
        phase, raw = self.base.command(arm, obs)
        return phase, self.profile.apply(arm, self.base, obs, raw)
