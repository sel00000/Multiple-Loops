"""Small Korean language-conditioned RGB-D trajectory policy, fitted from LeRobot.

DM05 and this policy have independent text parameters. The second model uses a
character kernel to select a Cartesian regression head. Training poses come from
the recorded actions. No ground truth or IK trajectory generator runs at test.
"""

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from .dm05 import OPTIONS
from .dm05_intent import EXAMPLES, LABELS
from .episodes import DEFAULT_STEPS, digest, write_json
from .lerobot_data import read_episodes
from .scene import DT, TASKS
from .sensors import Projection


def grams(prompt):
    text = "".join(unicodedata.normalize("NFC", prompt).lower().split())
    return {text[i : i + n] for n in (1, 2, 3) for i in range(len(text) - n + 1)}


def text_features(prompts, vocab):
    matrix = np.array(
        [[len(k) ** 0.5 if k in words else 0 for k in vocab] for words in map(grams, prompts)]
    )
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-8)


def text_fit():
    prompts, labels = [], []
    for i, key in enumerate(LABELS):
        examples = EXAMPLES[i] + ([TASKS[key].prompt] if key in TASKS else [])
        prompts.extend(examples)
        labels.extend([i] * len(examples))
    vocab = sorted(set().union(*map(grams, prompts)))
    x = text_features(prompts, vocab)
    y = np.eye(len(LABELS))[labels]
    w = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), y)
    return vocab, w


def design(anchors, tcp):
    # Learn displacement from the actual home pose. Use the two measured
    # displacements in units of 10 cm to condition every target in the episode.
    return np.r_[1.0, (anchors - np.asarray(tcp[:2])).ravel() / 0.1]


def train(root):
    x, y = {t: [] for t in OPTIONS}, {t: [] for t in OPTIONS}
    receipts = []
    for name, meta, ep in read_episodes(root / "lerobot", gravity="earth"):
        k = meta["task"]
        if len(ep["action"]) != DEFAULT_STEPS or meta["prompt"] != TASKS[k].prompt:
            raise ValueError("unaligned action or language target")
        anchors = Projection(meta["camera"]).anchors(ep["rgb"][0], ep["depth"][0])
        home = ep["tcp"][0]
        x[k].append(design(anchors, home))
        y[k].append(np.c_[ep["target_tcp"] - home, ep["action"][:, -1]])
        receipts.append([k, name, meta["lerobot_sha256"]])
    weights = []
    for k in OPTIONS:
        a = np.array(x[k])
        if len(a) < 5 or np.linalg.matrix_rank(a) < 5:
            raise ValueError(f"insufficient spatial coverage: {k}")
        target = np.asarray(y[k]).reshape(len(a), -1)
        w = np.linalg.solve(a.T @ a + 1e-4 * np.diag([0, 1, 1, 1, 1]), a.T @ target)
        weights.append(w.reshape(5, DEFAULT_STEPS, 4))
    vocab, text = text_fit()
    path = root / "checkpoints/grounded.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=LABELS, vocab=vocab, text=text, weights=weights)
    write_json(
        path.with_suffix(".json"),
        {
            "sha256": digest(path),
            "samples": receipts,
            "labels": LABELS,
            "dt": DT,
            "steps": DEFAULT_STEPS,
            "gravity": "earth",
        },
    )
    return path


class GroundedPolicy:
    name = "grounded"

    def __init__(self, root, task, prompt):
        path = root / "checkpoints/grounded.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["sha256"] != digest(path) or meta["dt"] != DT or meta["gravity"] != "earth":
            raise ValueError("invalid grounded policy")
        with np.load(path, allow_pickle=False) as model:
            scores = text_features([prompt], model["vocab"]) @ model["text"]
            rank = np.argsort(scores[0])
            key = str(model["labels"][rank[-1]])
            score = float(scores[0, rank[-1]])
            gap = score - float(scores[0, rank[-2]])
            if key != task or key not in TASKS or score < 0.12 or gap < 0.04:
                raise ValueError("second_language_stage_abstained")
            self.w = model["weights"][rank[-1]]
        self.provenance = {
            "checkpoint_sha256": meta["sha256"],
            "language_head": key,
            "score": score,
            "gap": gap,
        }
        self.info = {"steps": len(self.w[0])}

    def reset(self, calibration, index):
        self.camera = Projection(calibration)
        self.plan = None

    def target(self, obs):
        if self.plan is None:
            anchors = self.camera.anchors(obs.rgb, obs.depth)
            self.plan = np.einsum("i,itj->tj", design(anchors, obs.tcp), self.w)
            self.plan[:, :3] += obs.tcp
            self.plan[:, 3] = self.plan[:, 3].clip(0, 1)
        return self.plan[round(obs.time / DT)]

    def command(self, arm, obs):
        a = self.target(obs)
        return self.name, np.r_[arm.ik(a[:3]), a[3]]


class GuidedPolicy:
    """Execute PocketDP3 in transit, use a validated second prediction near contact."""

    name = "guided"

    def __init__(self, pocket, guide):
        self.base, self.guide = pocket, guide
        self.info = pocket.info
        self.provenance = {"pocket": pocket.provenance, "guide": guide.provenance}

    def reset(self, calibration, index):
        self.base.reset(calibration, index)
        self.guide.reset(calibration, index)
        self.provenance["corrected_ticks"] = 0

    def command(self, arm, obs):
        target = self.guide.target(obs)
        _, action = self.base.command(arm, obs)
        proposal = self.base.proposed_tcp
        error = np.linalg.norm(proposal - target[:3])
        if error > 0.060:
            raise ValueError("trajectory_disagreement")
        if target[2] < 0.31 and error < 0.025:
            self.provenance["corrected_ticks"] += 1
            action = np.r_[arm.ik(target[:3]), action[-1]]
        return self.name, action


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/table"))
    print(train(parser.parse_args().root))
