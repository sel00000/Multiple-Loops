"""Train the joint model from local, verified train episodes. No evaluation traces."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .control import HOME
from .episodes import write_json
from .lerobot_data import read_episodes
from .mission import phrases
from .scene import ROOT, TASKS
from .unified_model import DEFAULT, VERSION, anchors, encode, fingerprint, pieces


def features(texts, power):
    vocab = np.array(sorted(set().union(*map(pieces, texts))))
    counts = encode(texts, vocab, np.ones(len(vocab))) > 0
    idf = np.log(1 + len(texts) / (1 + counts.sum(0))) ** power
    idf *= np.array([min(2, len(k)) ** 0.3 for k in vocab])
    idf = idf.astype(np.float32)
    return vocab, idf, encode(texts, vocab, idf)


def executive(data):
    labels = list(data)
    texts = [s for group in data.values() for s in group]
    y = np.eye(len(labels))[[i for i, k in enumerate(labels) for _ in data[k]]]
    vocab, idf, x = features(texts, 0.85)
    lex = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), y)
    # Teach that a requested region may be absent, actionable, or already seated.
    # Counterfactual scenes with distractors, partial visibility and label noise
    # in the language posterior. No evaluation images or utterances are used.
    from .unified_model import softmax

    rng = np.random.default_rng(3301)
    queries = np.repeat(x @ lex, 12, axis=0)
    target = np.repeat(y, 12, axis=0)
    action = np.arange(len(target)) % 3
    shown = rng.random(queries.shape) < 0.28
    done = shown & (rng.random(queries.shape) < 0.45)
    shown[target > 0] = action > 0
    done[target > 0] = action == 2
    probs = softmax(
        (queries + rng.normal(0, 0.09, queries.shape)) * rng.uniform(7, 40, (len(queries), 1))
    )
    states = np.c_[np.ones(len(target)), (probs * shown).sum(1), (probs * done).sum(1)]
    actions = np.linalg.lstsq(states, np.eye(3)[action], rcond=None)[0]
    return {"labels": labels, "vocab": vocab, "idf": idf, "lex": lex, "actions": actions}


def neural_query(groups):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(27)
    # Learn the meaning of the part name independently of the action verb.
    sentences, labels = [], []
    for i, group in enumerate(groups.values()):
        for s in group:
            sentences.append(s)
            labels.append(i)
    vocab, idf, x = features(sentences, 0.5)
    data = torch.tensor(x)
    y = torch.tensor(labels)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, len(groups)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.0001)
    for _ in range(550):
        pred = net(torch.nn.functional.dropout(data, 0.2))
        loss = nn.functional.cross_entropy(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if (net(data).argmax(-1) != y).any():
        raise ValueError("failed to learn training vocabulary")
    w, b, f, g = [v.detach().numpy() for v in net.parameters()]
    return {
        "motor_vocab": vocab,
        "motor_idf": idf,
        "language_0": w.T,
        "bias_0": b,
        "language_1": f.T,
        "bias_1": g,
    }


def demonstrated_motion(path):
    inputs, outputs, hashes = [], [], []
    heights = {k: [] for k in TASKS}
    for name, meta, frames in read_episodes(path, gravity="earth"):
        phases = frames["phase"]
        targets = frames["target_tcp"].astype(float)
        if len(targets) != 89 or meta["split"] != "train" or meta["source"] != "expert":
            raise ValueError("unexpected training episode")
        # Labels come from demonstration commands at contact, never simulator states.
        src = np.median(targets[phases == "settle"], axis=0)
        dst = np.median(targets[phases == "seat"], axis=0)
        heights[meta["task"]].append(src[2])
        inputs.append(anchors(src, dst, HOME))
        outputs.append(np.c_[targets - HOME, frames["action"][:, -1]])
        hashes.append(meta["lerobot_sha256"])
    if (
        min(map(len, heights.values())) < 5
        or np.linalg.matrix_rank(inputs) < 6
        or len(set(hashes)) != len(hashes)
    ):
        raise ValueError("insufficient distinct demonstrations")
    y = np.array(outputs).reshape(len(inputs), -1)
    w = np.linalg.lstsq(inputs, y, rcond=None)[0]
    return (
        w.reshape(6, 89, 4),
        [np.median(x) for x in heights.values()],
        hashes,
        float(abs(inputs @ w - y).max()),
    )


def store(path, arrays, meta, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        cache = Path(tmp) / "unified.npz"
        np.savez_compressed(cache, **arrays)
        header = dict(meta, schema=VERSION, sha256=fingerprint(cache))
        write_json(cache.with_suffix(".json"), header)
        if exclusive:
            # Atomic no-clobber publication. NPZ is visible only after its sidecar.
            os.link(cache.with_suffix(".json"), path.with_suffix(".json"))
            try:
                os.link(cache, path)
            except OSError:
                path.with_suffix(".json").unlink()
                raise
        else:
            os.replace(cache, path)
            os.replace(cache.with_suffix(".json"), path.with_suffix(".json"))
    return header


def train(
    path=DEFAULT.parent / "base.npz",
    table=ROOT / "runs/table/lerobot",
    pair=ROOT / "runs/fit/lerobot",
):
    from .fit_policy import fit
    from .transfer_rig import CHECKPOINT, motion_shapes
    from .workcell import PARTS

    data = phrases()
    # Short noun-only spans occur in natural reverse-order instructions.
    nouns = {
        "pick_place": ["블록", "큐브"],
        "peg_in_hole": ["핀", "사각핀"],
        "part_fit": ["커넥터", "플러그"],
        "panel_mount": ["패널", "태양광 패널", "태양전지판"],
        "satellite_join": ["본체", "위성 본체"],
        "module_dock": ["모듈", "위성 모듈"],
        "sensor_insert": ["센서", "센서 모듈"],
    }
    for key, words in nouns.items():
        data[key].extend(words)
    # Contrastive negatives for similar types of motion. Covers disturbances
    # and sorting in contrast to simple block transport.
    data["case:08"].extend(["외력 뒤 복구", "외력을 받은 큐브 복구", "외력으로 밀린 큐브를 정돈해"])
    data["case:20"].extend(["블록 16개 무작위 정렬", "무작위 블록 정렬"])
    bundle = executive(data)
    bundle.update(neural_query({k: data[k] for k in PARTS}))
    motion, heights, sha, err = demonstrated_motion(table)
    # There is no sensor trajectory in the training set. Its physical dimensions
    # are known in the part catalog. Its non-central grasp must be learned.
    heights.append(PARTS["sensor_insert"].pinch_height)
    b = fit(pair)
    bundle.update(
        table=list(PARTS),
        motion=motion,
        heights=heights,
        gain=np.zeros(len(PARTS)),
        pair_mean=b.mean_features,
        pair_scale=b.scale,
        pair_weights=b.weights,
        pair_blind=b._blind,
        pair_info=json.dumps({k: b.report[k] for k in ("format", "fps", "steps")}),
    )
    for (side, phase), curve in motion_shapes().items():
        bundle[f"curve_{side}_{phase}"] = curve
    meta = {
        "demonstrations": {"table": len(sha), "pair": b.report["episodes"]},
        "table_frames_sha256": sha,
        "pair_train_seeds": b.report["train_seeds"],
        "timing": {"file": str(CHECKPOINT.relative_to(ROOT)), "sha256": fingerprint(CHECKPOINT)},
        "pair_sha256": [r["sha256"] for r in b.report["demonstrations"]],
        "table_max_abs_fit_error": err,
        "training_prompts": [s for group in data.values() for s in group],
        "weights_source": "train",
        "revision": 0,
        "new_geometry": "sensor_insert",
        "adaptations": [],
    }
    return store(path, bundle, meta, exclusive=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT.parent / "base.npz")
    p.add_argument("--table", type=Path, default=ROOT / "runs/table/lerobot")
    p.add_argument("--pair", type=Path, default=ROOT / "runs/fit/lerobot")
    args = p.parse_args()
    report = train(args.output, args.table, args.pair)
    print(report["sha256"], report["demonstrations"], report["table_max_abs_fit_error"])
