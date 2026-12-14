"""Optional offline veto for the six original table skills only.

Use the existing seven-way learned intent readout on the frozen DM0.5 image
and text prefix. The raw first token is diagnostic, not the readout decision.
No A/B labels, canonical instruction or predicted key are added to the clause.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .dm05 import OPTIONS, local_model
from .dm05_intent import FEATURE_ID, predict
from .episodes import digest


def review(key: str, clause: str, rgb: np.ndarray, root: Path = Path("runs/table")) -> dict:
    if key not in OPTIONS:
        return {"allowed": False, "reason": "unsupported_dm05_skill"}
    if (
        not clause.strip()
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or not rgb.size
    ):
        raise ValueError("expected a Korean clause and a nonempty uint8 RGB frame")
    path = Path(root) / "checkpoints/dm05_intent.npz"
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if digest(path) != manifest["sha256"] or manifest["feature_id"] != FEATURE_ID:
        raise ValueError("DM05 intent checkpoint mismatch")
    model = local_model()
    if any(model.identity[k] != manifest[k] for k in ("model", "revision", "weights_sha256")):
        raise ValueError("DM05 checkpoint identity mismatch")
    feature, token = model.intent_features(clause, rgb)
    answer, evidence = predict(path, feature)
    predicted = None if answer == "0" else evidence["label"]
    reason = (
        "model_abstained"
        if predicted is None
        else "approved"
        if predicted == key
        else "disagreement"
    )
    return {
        **model.identity,
        **evidence,
        "feature_id": FEATURE_ID,
        "base_first_token": token,
        "clause": clause,
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "predicted": predicted,
        "allowed": reason == "approved",
        "reason": reason,
    }
