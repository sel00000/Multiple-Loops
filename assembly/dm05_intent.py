"""Seven-class linear readout of the frozen OpenDM multimodal prefix."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path

import numpy as np

from .dm05 import CATALOG, OPTIONS, REVISION, local_model
from .episodes import digest, training_set, write_json
from .scene import GRAVITIES, TASKS, run_root

# One catalog instruction plus three extra Korean phrasings per skill. Class 7 is abstention.
EXAMPLES = [
    ["A에서 블록을 꺼내 B로 옮겨", "A의 큐브를 B 표시 위에 올려", "A의 블록을 B에 두세요"],
    [
        "A의 사각핀을 B까지 옮겨서 끼워",
        "A의 핀을 B 구멍에 꽂아줘",
        "A에서 핀을 집고 B의 홀에 삽입하세요",
    ],
    [
        "A의 커넥터를 B에 연결해",
        "A에서 커넥터를 들어서 B의 슬롯에 장착해",
        "A에 있는 플러그를 B에 꽂으세요",
    ],
    [
        "A에 달린 태양전지판을 B 프레임에 부착해",
        "A의 패널을 B에 조립해",
        "A에서 태양광 패널을 B로 옮겨 달아 줘",
    ],
    ["A 위성 전체를 B 상단에 결합해", "A 본체를 B 위에 안착해", "A 위성을 B 위성 위에 쌓아 주세요"],
    ["A의 모듈을 B에 결합해", "A의 소형 모듈을 B에 도킹", "A의 작은 위성 모듈을 B에 연결하세요"],
    [
        "A에서 B로 밥을 가져와",
        "A에서 B로 무언가를 옮겨줘",
        "A를 B에",
        "A에 있는 물체를 B로 움직여 줘",
        "그냥 해 줘",
    ],
]

LABELS = (*OPTIONS, "hold")
FEATURE_ID = hashlib.sha256((REVISION + CATALOG + "last_hidden_state[-1]/nf4").encode()).hexdigest()
PENALTY = 0.15
MIN_SCORE = 0.30
MIN_GAP = 0.10


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-6)


def fit_linear(features, labels):
    """Ridge regression in the smaller sample space."""
    center = features.mean(axis=0)
    x = unit(features - center)
    y = np.eye(len(LABELS))[labels]
    coef = x.T @ np.linalg.solve(x @ x.T + PENALTY * np.eye(len(x)), y)
    return center, coef.astype(np.float32)


def fit(root, gravity):
    path = root / "checkpoints/dm05_intent.npz"
    path.parent.mkdir(exist_ok=True, parents=True)
    images = {}
    for task in OPTIONS:
        episodes = training_set(root, task, gravity=gravity)
        images[task] = [
            (key, meta["frames_sha256"], data["rgb"][0].copy())
            for key, meta, data in islice(episodes, len(EXAMPLES[-1]))
        ]
        if len(images[task]) < len(EXAMPLES[-1]):
            raise ValueError(f"need at least five successful training episodes for {task}")
    dm = local_model()
    features, labels, manifest = [], [], []
    for i, paraphrases in enumerate(EXAMPLES):
        prompts = ([TASKS[OPTIONS[i]].prompt] if i < len(OPTIONS) else []) + paraphrases
        for j, prompt in enumerate(prompts):
            # Vary the image independently of the request so the scene alone cannot determine the answer.
            scene = OPTIONS[(i + j) % len(OPTIONS)]
            key, sha, rgb = images[scene][j]
            feature, token = dm.intent_features(prompt, rgb)
            features.append(feature)
            labels.append(i)
            manifest.append(
                {
                    "instruction": prompt,
                    "label": LABELS[i],
                    "scene": scene,
                    "episode": key,
                    "sha256": sha,
                    "base_first_token": token,
                }
            )
        print("encoded", LABELS[i], len(prompts), flush=True)
    center, coef = fit_linear(np.asarray(features), np.asarray(labels))
    np.savez(path, center=center, coef=coef, feature_id=FEATURE_ID, labels=LABELS)
    write_json(
        path.with_suffix(".json"),
        {
            **dm.identity,
            "samples": manifest,
            "gravity": gravity,
            "penalty": PENALTY,
            "feature_id": FEATURE_ID,
            "sha256": digest(path),
        },
    )
    print(path, len(labels), "examples")


def predict(path, feature):
    with np.load(path, allow_pickle=False) as data:
        if data["feature_id"].item() != FEATURE_ID or tuple(data["labels"]) != LABELS:
            raise ValueError("incompatible OpenDM readout, run fit-intent again")
        scores = unit(feature - data["center"]) @ data["coef"]
    if scores.shape != (len(LABELS),) or not np.isfinite(scores).all():
        raise ValueError("invalid DM05 intent scores")
    second, best = np.argsort(scores)[-2:]
    score, gap = float(scores[best]), float(scores[best] - scores[second])
    accepted = best < len(OPTIONS) and score >= MIN_SCORE and gap >= MIN_GAP
    return str(best + 1) if accepted else "0", {
        "label": LABELS[best],
        "score": score,
        "gap": gap,
        "intent_sha256": digest(path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--gravity", choices=GRAVITIES, default="earth")
    args = parser.parse_args()
    fit(run_root(args.root, args.gravity), args.gravity)
