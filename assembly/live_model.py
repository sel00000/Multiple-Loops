"""Live imitation on one PyTorch device. See architecture/learning_math.md."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from .control import DOWN
from .scene import DT

# Section A.1 uses 4 executed steps at 20 Hz. Preserve the 200 ms query period.
H = 5
E = round(0.2 / DT)
D, LEVELS, CANDIDATES = 7, 10, 8
POSE_FLOOR = [0.01, 0.05, 0.01, 0.1, 0.1, 0.1, 0.05]


def image(rgb):
    return np.ascontiguousarray(rgb[::8, ::8].transpose(2, 0, 1))


def pose(frame, tcp, rotation, grip):
    vector = Rotation.from_matrix(rotation @ DOWN.T).as_rotvec()
    return np.r_[frame.encode(tcp), vector, grip].astype(np.float32)


def features(frame, tcp, rotation, state, seconds):
    phase = (2 * np.pi / 10) * seconds * np.array([1, 2, 4, 8])
    return np.r_[
        pose(frame, tcp, rotation, state[-1]), state[:6], np.sin(phase), np.cos(phase)
    ].astype(np.float32)


def intervention_rows(episode, frame, operator):
    """Keep only successful, committed operator segments of this live training run."""
    meta, rows = episode.meta, episode.rows
    if meta["split"] != "train" or meta["source"] != operator or not meta["outcome"]["success"]:
        return None
    teacher = {"umi": "human", "scripted": "scripted"}[operator]
    starts = np.flatnonzero([r["phase"] == teacher for r in rows])
    if not len(starts):
        return None
    # Pad with the last action of this segment. Never read policy labels.
    targets = np.zeros((len(rows), D), np.float32)
    states, images = [], []
    for i in starts:
        r = rows[i]
        targets[i] = pose(frame, r["target_tcp"], r["target_rotation"], r["action"][-1])
        states.append(features(frame, r["tcp"], r["rotation"], r["state"], r["active_tick"] * DT))
        images.append(image(r["rgb"]))
    # Stop at the first hand-back (even if a segment id is later reused).
    segments = np.array([row["segment"] for row in rows])
    eligible = np.array([row["phase"] == teacher for row in rows])
    idx = starts[:, None] + np.arange(H)
    bounded = idx.clip(max=len(rows) - 1)
    valid = np.logical_and.accumulate(
        (idx < len(rows)) & eligible[bounded] & (segments[bounded] == segments[starts, None]),
        axis=1,
    )
    actions = targets[starts[:, None] + np.cumsum(valid, axis=1) - 1]
    return tuple(torch.from_numpy(np.asarray(x)) for x in (images, states, actions, valid))


def schedule():
    # Integral of beta(s) = 0.1 + 9.9s, including the clean endpoint at index zero.
    s = torch.arange(LEVELS + 1, dtype=torch.float64) / LEVELS
    return torch.exp(-0.1 * s - 4.95 * s.square()).float()


def denoising_loss(clean, estimate, mask, alpha_bar):
    """Original bc_loss in x0 parameterization. Equal weight per valid start, even at hand-back."""
    error = (clean - estimate).square().sum(-1)
    mse = (error * mask).sum(-1) * H / mask.sum(-1).clamp_min(1)
    return (mse * alpha_bar / (1 - alpha_bar)).mean()


class LiveModel(nn.Module):
    """Conditional diffusion in fixture coordinates. No pretrained encoder or prior dataset."""

    def __init__(self):
        super().__init__()
        self.register_buffer("alpha_bar", schedule())
        for key, n in (("state", 13), ("action", D)):
            self.register_buffer(key + "_mean", torch.zeros(n))
            self.register_buffer(key + "_std", torch.ones(n))
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=3, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.Tanh(),
        )
        width = 192
        self.freq = nn.Parameter(torch.randn(16) * 0.2)
        self.input = nn.Linear(32 + 21 + H * D + 32, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(3)
        )
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(width, H * D))

    def fit(self, episodes):
        """Freeze statistics once, using each eligible tick exactly once (no padded rows)."""
        for key, values, floor in (
            ("state", [ep[1][:, :13] for ep in episodes], POSE_FLOOR + [0.1] * 6),
            ("action", [ep[2][:, 0] for ep in episodes], POSE_FLOOR),
        ):
            x = torch.cat(values)
            getattr(self, key + "_mean").copy_(x.mean(0))
            getattr(self, key + "_std").copy_(x.std(0, correction=0).clamp_min(x.new_tensor(floor)))

    def condition(self, images, state):
        rgb = images.float() / 255
        if self.training:
            gain = torch.rand((len(rgb), 3, 1, 1), device=rgb.device) * 0.4 + 0.8
            rgb = (rgb * gain).clamp(0, 1)
        q = (state[:, :13] - self.state_mean) / self.state_std
        return torch.cat((q, state[:, 13:], self.encoder(rgb - 0.5)), dim=-1)

    def forward(self, obs, noisy, level):
        phase = 2 * torch.pi * self.freq * (level[:, None] - 1)
        h = self.input(torch.cat((obs, noisy.flatten(1), phase.sin(), phase.cos()), -1))
        for block in self.blocks:
            h = h + block(h)
        return self.output(h).reshape(-1, H, D)

    def loss(self, images, state, actions, valid):
        clean = (actions - self.action_mean) / self.action_std
        level = torch.randint(1, LEVELS + 1, (len(clean),), device=clean.device)
        a = self.alpha_bar[level, None, None]
        noisy = a.sqrt() * clean + (1 - a).sqrt() * torch.randn_like(clean)
        estimate = self(self.condition(images, state), noisy, level)
        return denoising_loss(clean, estimate, valid, a.flatten())

    @torch.inference_mode()
    def sample(self, rgb, state, generator):
        """CPU actor, one image encoding for all eight DDIM (eta=1) candidates."""
        obs = self.condition(torch.from_numpy(rgb[None]), torch.from_numpy(state[None]))
        x = torch.randn(CANDIDATES, H, D, generator=generator)
        for t in range(LEVELS, 0, -1):
            level = torch.full((CANDIDATES,), t)
            x0 = self(obs.expand(CANDIDATES, -1), x, level).clamp(-8, 8)
            prev, now = self.alpha_bar[t - 1], self.alpha_bar[t]
            alpha = now / prev
            x = ((1 - alpha) * prev.sqrt() * x0 + (1 - prev) * alpha.sqrt() * x) / (1 - now)
            if t > 1:
                sigma = ((1 - prev) * (1 - alpha) / (1 - now)).sqrt()
                x += sigma * torch.randn(x.shape, generator=generator)
        return (x[:, :E] * self.action_std + self.action_mean).numpy()
