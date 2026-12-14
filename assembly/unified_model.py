"""Two local language policies over calibrated detections, with one portable set of weights.

The executive proposes a skill and judges presence/completion in the visible scene.
The motor policy independently binds Korean text to metric RGB-D regions. It never
receives a scene name, expected key, seed, reward, state of the physics engine or demo ID.
"""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from .scene import ROOT

DEFAULT = ROOT / "runs/autonomy/unified.npz"
VERSION = "a0912-multitask-v1"
# Unit/spacing normalisation. No mapping from keywords to skill IDs in either model.
NORMAL = {
    "큐브": "블록",
    "네개": "4개",
    "네쌍": "4쌍",
    "네블록": "4개블록",
    "블록네개": "블록4개",
    "블록두개": "2개블록",
    "두팔": "양팔",
    "두블록": "2개블록",
    "두층": "2단",
    "블럭": "블록",
}
FILLER = re.compile(
    "해주시겠어요|해주세요|해줘요|해줘|주세요|줄래|줘|그다음|마지막으로|위해서|끝까지|집어서|단단히|차례로|먼저"
)


def normalize(sentence):
    s = "".join(unicodedata.normalize("NFKC", sentence).lower().split())
    for src, dst in NORMAL.items():
        s = s.replace(src, dst)
    s = re.sub(r"(\d+개)(블록|핀|모듈|패널|커넥터|센서)", r"\2\1", s)
    return FILLER.sub("", s)


def pieces(text):
    s = normalize(text)
    return {s[j : j + n] for n in (1, 2, 3, 4) for j in range(len(s) - n + 1)}


def encode(texts, vocabulary, weights):
    ids = {w: i for i, w in enumerate(vocabulary)}
    x = np.zeros((len(texts), len(ids)), np.float32)
    for r, s in enumerate(texts):
        cols = [ids[t] for t in pieces(s) if t in ids]
        x[r, cols] = weights[cols]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def anchors(source, goal, home):
    a, b, q = [np.asarray(p, dtype=float) for p in (source, goal, home)]
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (a, b, q)):
        raise ValueError("invalid metric observation")
    if abs(a[2] - b[2]) > 0.0012:
        raise ValueError("inconsistent seated heights")
    return np.r_[
        1.0, (a[:2] - q[:2]) / 0.1, (b[:2] - q[:2]) / 0.1, ((a[2] + b[2]) / 2 - q[2]) / 0.1
    ]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def softmax(a):
    out = np.exp(a - np.max(a, axis=-1, keepdims=True))
    return out / out.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, arrays, metadata):
        self.a, self.metadata = arrays, metadata
        self.labels = tuple(str(k) for k in arrays["labels"])
        self.table = tuple(str(k) for k in arrays["table"])
        self.sha256 = metadata["sha256"]

    @classmethod
    def load(cls, path=DEFAULT):
        import io

        path = Path(path)
        raw = path.read_bytes()
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("schema") != VERSION or meta.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("invalid model digest or schema")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            a = dict(data)
        from .transfer_cases import CASES
        from .workcell import PARTS

        dims = {
            "motion": (6, 89, 4),
            "gain": (7,),
            "heights": (7,),
            "table": (7,),
            "labels": (34,),
            "lex": (len(a["vocab"]), 34),
            "idf": (len(a["vocab"]),),
            "actions": (3, 3),
            "motor_idf": (len(a["motor_vocab"]),),
            "language_0": (len(a["motor_vocab"]), 64),
            "bias_0": (64,),
            "language_1": (64, 7),
            "bias_1": (7,),
            "pair_mean": (8,),
            "pair_scale": (8,),
            "pair_weights": (2, 35, 449, 7),
            "pair_blind": (449, 2, 7),
        }
        if any(k not in a or a[k].shape != shape for k, shape in dims.items()):
            raise ValueError("invalid model dimensions")
        labels = {*PARTS, "pair", *("case:" + c for c in CASES)}
        if set(a["labels"]) != labels or tuple(a["table"]) != tuple(PARTS):
            raise ValueError("invalid model vocabulary")
        if len(set(meta.get("pair_train_seeds", []))) != 96:
            raise ValueError("incomplete paired training provenance")
        curves = {
            f"curve_{side}_{phase}"
            for side in range(2)
            for phase in [
                "index",
                "approach",
                "touch",
                "lift",
                "carry",
                "lower",
                "fit",
                "withdraw",
                "park",
            ]
        }
        if any(k not in a or a[k].ndim != 1 or len(a[k]) < 2 for k in curves):
            raise ValueError("incomplete motion phases")
        if any(not np.isfinite(v).all() for v in a.values() if v.dtype.kind in "fc"):
            raise ValueError("non-finite model")
        if np.max(np.abs(a["gain"])) > 1.5:
            raise ValueError("calibration outside envelope")
        return cls(a, meta)

    def propose(self, clause):
        """Language prior over macro actions. Inventory is checked before motion."""
        a = self.a
        x = encode([clause], a["vocab"], a["idf"])[0]
        scores = x @ a["lex"]
        rank = np.argsort(scores)
        best, other = rank[-1], rank[-2]
        return self.labels[best], float(scores[best]), float(scores[best] - scores[other])

    def executive(self, clause, visible):
        """Cross a language query with visible part identities and their observed state."""
        key, score, gap = self.propose(clause)
        if score < 0.07 or gap < 0.012:
            raise ValueError("uncertain_intent")
        if key not in visible:
            raise ValueError("part_not_visible")
        token = visible[key]
        if any(not isinstance(v.get("done"), (bool, np.bool_)) for v in visible.values()):
            raise ValueError("invalid_visual_status")
        # Learned three-way action (hold, approach, advance to next subgoal).
        candidate = self.labels.index(key)
        q = encode([clause], self.a["vocab"], self.a["idf"])[0] @ self.a["lex"]
        present = np.array([float(k in visible) for k in self.labels])
        finished = np.array(
            [float(visible[k]["done"]) if k in visible else 0.0 for k in self.labels]
        )
        attention = softmax(q * 40)
        z = np.array([1.0, attention @ present, attention @ finished])
        scores = z @ self.a["actions"]
        state = ("hold", "approach", "advance")[int(np.argmax(scores))]
        if (
            state == "hold"
            or (state == "advance") != bool(token["done"])
            or np.argmax(q) != candidate
        ):
            raise ValueError("visual_action_conflict")
        return {"key": key, "score": score, "gap": gap, "action": state}

    def command(self, clause, visible, home):
        """Separate neural text query and metric attention, followed by one shared BC decoder."""
        a = self.a
        text = encode([clause], a["motor_vocab"], a["motor_idf"])[0]
        query = softmax(
            np.maximum(text @ a["language_0"] + a["bias_0"], 0) @ a["language_1"] + a["bias_1"]
        )
        target = int(query.argmax())
        if query[target] < 0.52 or not visible:
            raise ValueError("motor_language_uncertain")
        # Input order and semantic keys are immaterial to binding. Use the actual
        # height of each handling fixture measured from the depth map.
        regions = list(visible.values())
        z = np.array([r["source"][2] for r in regions])
        similarity = np.exp(-0.5 * ((z[:, None] - a["heights"]) / 0.00075) ** 2)
        bind = similarity @ query
        idx = int(np.argmax(bind))
        if not np.isfinite(bind).all() or bind[idx] < 0.45 or (bind > 0.4).sum() != 1:
            raise ValueError("no_unique_grasp_region")
        key = self.table[target]
        token = regions[idx]
        if token is not visible.get(key) or token["done"]:
            raise ValueError("motor_visual_conflict")
        goal = np.array(token["goal"], dtype=float, copy=True)
        delta = a["gain"][target] * np.asarray(token.get("offset", np.zeros(2)))
        if delta.shape != (2,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > 0.018:
            raise ValueError("invalid_calibration")
        goal[:2] += delta
        basis = anchors(token["source"], goal, home)
        t = np.einsum("i,itk->tk", basis, a["motion"])
        t[:, :3] += home
        t[:, 3] = t[:, 3].clip(0, 1)
        if (
            not np.isfinite(t).all()
            or np.any(t[:, :3] < [0.28, -0.4, 0.115])
            or np.any(t[:, :3] > [0.91, 0.4, 0.52])
        ):
            raise ValueError("trajectory_bounds")
        return {
            "trajectory": t,
            "key": key,
            "motor_score": float(query[target]),
            "binding": float(bind[idx]),
            "correction_mm": (1000 * delta).tolist(),
        }

    def dual(self, clause, rgb, state):
        from .fit_camera import detect
        from .fit_policy import Policy

        if self.propose(clause)[0] != "pair":
            raise ValueError("dual_intent_required")
        measurement = detect(rgb)
        if np.any(abs(measurement - self.a["pair_mean"].reshape(4, 2)) > 0.055):
            raise ValueError("dual_outside_training_envelope")
        p = Policy(
            json.loads(str(self.a["pair_info"])),
            *[self.a["pair_" + s] for s in ("mean", "scale", "weights", "blind")],
        )
        return p.predict(measurement, state).astype(np.float32)

    def curves(self):
        return {(int(k[6]), k[8:]): v for k, v in self.a.items() if k.startswith("curve_")}
