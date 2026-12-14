"""Train the local PocketDP3 implementation or a compact ACT-style CVAE."""

import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from .control import DOWN, Arm
from .episodes import SCHEMA, digest, training_set, write_json
from .scene import DT, ROOT
from .sensors import N_POINTS, Projection

HORIZON = 8
EXECUTE = 3
DEVICE = os.environ.get("ASSEMBLY_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class FixtureFrame:
    """Affine coordinates from RGB-D. Y=0 at A and Y=1 at B, lateral X in metres."""

    def __init__(self, anchors):
        self.a, b = anchors
        self.span = b - self.a

    def encode(self, xyz):
        x, y, z = np.moveaxis(xyz, -1, 0)
        u = (y - self.a[1]) / self.span[1]
        return np.stack([x - self.a[0] - u * self.span[0], u, z], axis=-1)

    def decode(self, local):
        dx, u, z = local
        return np.r_[self.a + u * self.span + [dx, 0.0], z]

    def features(self, tcp, grip, seconds):
        # Elapsed control time is available online. No expert phase or episode length.
        phase = np.asarray(seconds)[..., None] * (2 * np.pi / 10.0) * np.array([1, 2, 4, 8])
        return np.concatenate(
            [self.encode(tcp), np.asarray(grip)[..., None], np.sin(phase), np.cos(phase)], axis=-1
        )


def build_pocket():
    repo = ROOT.parent / "VLA/Diffusion_Policy-PocketDP3-main/PocketDP3/Pocket-3D-Diffusion-Policy"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from diffusers import DDIMScheduler
    from omegaconf import OmegaConf
    from pocket_diffusion_policy_3d.policy.pocket_dp3 import PocketDP3

    scheduler = DDIMScheduler(
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="sample",
        clip_sample=True,
    )
    shape = {
        "obs": {"point_cloud": {"shape": [N_POINTS, 3]}, "agent_pos": {"shape": [12]}},
        "action": {"shape": [4]},
    }
    cfg = OmegaConf.create(
        {
            "in_channels": 3,
            "out_channels": 64,
            "use_layernorm": True,
            "final_norm": "layernorm",
            "normal_channel": False,
        }
    )
    return PocketDP3(
        shape_meta=OmegaConf.create(shape),
        noise_scheduler=scheduler,
        horizon=HORIZON,
        n_obs_steps=2,
        n_action_steps=EXECUTE,
        num_inference_steps=2,
        encoder_output_dim=64,
        diffusion_step_embed_dim=64,
        pointcloud_encoder_cfg=cfg,
        mlp_hidden_dim=64,
        mlp_depth=4,
    )


def act_features(frame, tcp, grip, seconds, rotation):
    relative = Rotation.from_matrix(rotation @ DOWN.T).as_rotvec()
    return np.concatenate([frame.features(tcp, grip, seconds), relative], axis=-1)


def act_images(rgb):
    # Input image is 256 x 320, RGB. Keep memory bounded for long human traces.
    return np.moveaxis(rgb[..., ::4, ::4, :], -1, -3).astype(np.float32) / 255.0


class ACT(nn.Module):
    """Small action chunking Transformer with a training-only style posterior."""

    def __init__(self, dim=64, latent=16, state_dim=15):
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, dim, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 5)),
        )
        self.style = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, 4, 128, dropout=0.0, batch_first=True), 2
        )
        self.posterior = nn.Linear(dim, latent * 2)
        self.state_in = nn.Linear(state_dim, dim)
        self.action_in = nn.Linear(7, dim)
        self.style_in = nn.Linear(latent, dim)
        self.positions = nn.Parameter(torch.randn(1, 22, dim) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, HORIZON, dim) * 0.02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(dim, 4, 256, dropout=0.0, batch_first=True), 2
        )
        self.output = nn.Linear(dim, 7)
        for key, size in (("state", state_dim), ("action", 7)):
            self.register_buffer(key + "_mean", torch.zeros(size))
            self.register_buffer(key + "_std", torch.ones(size))

    def fit(self, data):
        for key in ("state", "action"):
            x = data[key]
            getattr(self, key + "_mean").copy_(x.mean(0))
            getattr(self, key + "_std").copy_(x.std(0).clamp_min(0.001))
        self.state_std[-3:].clamp_min_(0.02)

    def forward(self, image, state, actions=None):
        batch = len(state)
        q = self.state_in((state - self.state_mean) / self.state_std)[:, None]
        if actions is not None:
            target = (actions - self.action_mean) / self.action_std
            sequence = torch.cat([q, self.action_in(target) + self.queries], 1)
            mu, logvar = self.posterior(self.style(sequence)[:, 0]).chunk(2, -1)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum(-1).mean()
        else:
            z = state.new_zeros(batch, self.style_in.in_features)
        tokens = self.image_encoder(image).flatten(2).transpose(1, 2)
        memory = torch.cat((self.style_in(z)[:, None], q, tokens), 1) + self.positions
        pred = self.output(self.decoder(self.queries.expand(batch, -1, -1), memory))
        if actions is None:
            return pred * self.action_std + self.action_mean
        return F.l1_loss(pred, target) + 0.01 * kl


def windows(n, pocket):
    # PocketDP3.predict_action begins at index n_obs_steps - 1, ACT starts at zero.
    offsets = np.arange(HORIZON) - int(pocket)
    return np.clip(np.arange(n)[:, None] + offsets, 0, n - 1)


def human_segments(ep):
    """Remove tracker dropouts and never learn across a clutch release."""
    ids = np.flatnonzero(ep["phase"] == "human")
    if not len(ids):
        raise ValueError("human episode has no active controls")
    indices = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    starts = np.cumsum([0] + [len(group) for group in indices[:-1]])
    chunks = np.concatenate([windows(len(group), False) + first
                             for group, first in zip(indices, starts, strict=True)])
    return {**{k: v[ids] for k, v in ep.items()}, "time": np.arange(len(ids)) * DT}, chunks


def examples(root, task, source, pocket, gravity="earth"):
    data, provenance = defaultdict(list), []
    if pocket and source != "expert":
        raise ValueError("Pocket uses fixed vertical grasps. Train ACT for 6-DoF human motions.")
    offset = 0
    fk = Arm(task, gravity) if not pocket else None
    for name, meta, ep in training_set(root, task, source, gravity):
        n = len(ep["time"])
        proj = Projection(meta["camera"])
        frame = FixtureFrame(proj.anchors(ep["rgb"][0], ep["depth"][0]))
        chunk_ids = windows(n, pocket)
        if source == "human":
            ep, chunk_ids = human_segments(ep)
            n = len(ep["time"])
        if pocket:
            data["agent_pos"].append(frame.features(ep["tcp"], ep["state"][:, 6], ep["time"]))
            data["point_cloud"].append(np.stack([proj.cloud(d) for d in ep["depth"]]))
            data["action"].append(np.c_[frame.encode(ep["target_tcp"]), ep["action"][:, 6]])
        else:
            data["image"].append(act_images(ep["rgb"]))
            data["state"].append(
                act_features(
                    frame, ep["tcp"], ep["state"][:, -1], ep["time"] - ep["time"][0], ep["rotation"]
                )
            )
            rotations = []
            for command in ep["action"]:
                fk.command_tcp(command)
                rotations.append(fk.scratch.site_xmat[fk.site].reshape(3, 3).copy())
            relative = Rotation.from_matrix(np.stack(rotations) @ DOWN.T).as_rotvec()
            data["action"].append(np.c_[frame.encode(ep["target_tcp"]), relative, ep["action"][:, -1]])
        data["windows"].append(chunk_ids + offset)
        offset += n
        demo = {"id": name, "frames": n, "sha256": meta["frames_sha256"]}
        if "lerobot_sha256" in meta:
            demo["lerobot_sha256"] = meta["lerobot_sha256"]
        provenance.append(demo)
    if not provenance:
        raise ValueError(f"no successful {source} demonstrations in {root}/train/{task}")
    arrays = {
        k: torch.as_tensor(np.concatenate(v), dtype=torch.long if k == "windows" else torch.float32)
        for k, v in data.items()
    }
    return arrays, provenance


def train(args):
    if min(args.batch, args.updates) < 1:
        raise ValueError("batch size and updates must be positive")
    torch.manual_seed(args.seed)
    pocket = args.policy == "pocket"
    data, provenance = examples(args.root, args.task, args.source, pocket, args.gravity)
    if pocket:
        model = build_pocket()
        model.normalizer.fit({k: v for k, v in data.items() if k != "windows"})
    else:
        model = ACT()
        model.fit(data)
    parent = getattr(args, "init_checkpoint", None)
    transfer = {}
    if parent:
        initial = torch.load(parent, map_location="cpu", weights_only=True)
        source = initial["info"]
        if (
            source["task"],
            source["policy"],
            source["schema"],
            source.get("action_frame", "fixture" if pocket else None),
        ) != (args.task, args.policy, SCHEMA, "fixture"):
            raise ValueError("pretrained checkpoint does not match task, architecture or action frame")
        # Keep the pretrained input/output normalization as well as the denoising weights.
        model.load_state_dict(initial["state_dict"])
        transfer = {
            "parent_sha256": digest(parent),
            "parent_gravity": source.get("gravity", "earth"),
            "parent_updates": source["updates"],
        }
    lr = getattr(args, "lr", None)
    if lr is None:
        lr = 5e-5 if parent else 4e-4
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("invalid learning rate")
    model.to(DEVICE).train()
    data = {k: v.to(DEVICE) for k, v in data.items()}
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.updates, eta_min=lr * 0.05)
    log = []
    for i in range(1, args.updates + 1):
        t = torch.randint(len(data["windows"]), (args.batch,), device=DEVICE)
        idx = data["windows"][t]
        actions = data["action"][idx]
        if pocket:
            obs = {k: data[k][idx[:, :2]] for k in ("agent_pos", "point_cloud")}
            loss, _ = model.compute_loss({"obs": obs, "action": actions})
        else:
            loss = model(data["image"][t], data["state"][t], actions)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        if i in (1, args.updates) or i % 250 == 0:
            log.append([i, loss.item()])
            print(
                f"{args.task} {args.policy} {DEVICE} {i}/{args.updates}  loss {loss.item():.7f}",
                flush=True,
            )
    info = {
        "schema": SCHEMA,
        "policy": args.policy,
        "task": args.task,
        "gravity": args.gravity,
        "source": args.source,
        "seed": args.seed,
        "updates": args.updates,
        "batch": args.batch,
        "lr": lr,
        **transfer,
        "torch": str(torch.__version__),
        "horizon": HORIZON,
        "demonstrations": provenance,
        "batch_loss": log,
        "action_frame": "fixture",
        "steps": int(np.median([ep["frames"] for ep in provenance])),
    }
    suffix = "_human" if args.source == "human" else ""
    path = args.root / "checkpoints" / f"{args.policy}_{args.task}{suffix}.pt"
    if parent and path.resolve() == parent.resolve():
        raise ValueError("choose a separate run root to keep the pretrained checkpoint intact")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"info": info, "state_dict": model.cpu().state_dict()}, path)
    write_json(path.with_suffix(".json"), info)
    print(path)
