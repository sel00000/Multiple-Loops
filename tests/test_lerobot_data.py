import json
import os
from pathlib import Path

import numpy as np
import pytest

from assembly.episodes import experiment, recordings, training_set, write_json
from assembly.lerobot_data import MARKER, publish_dataset


def test_no_silent_fallback_for_incomplete_lerobot(tmp_path):
    (tmp_path / "lerobot").mkdir()
    with pytest.raises(FileNotFoundError):
        next(training_set(tmp_path, "pick_place"))
    assert list(training_set(tmp_path, "pick_place", source="human")) == []


def test_lerobot_expert_roundtrip_and_filtering(tmp_path):
    writer = Path(os.environ.get("LEROBOT_PYTHON", Path.home() / ".venvs/sat-lerobot/bin/python"))
    if not writer.is_file():
        pytest.skip("install scripts/requirements-lerobot.txt in the writer environment")
    task = "pick_place"
    experiment(task, "train", 1, directory=tmp_path)
    key, source, raw = next(recordings(tmp_path, task))
    for label, overrides in [
        ("failure", {"outcome": {"success": False}}),
        ("human", {"source": "human"}),
    ]:
        write_json(tmp_path / "train" / task / label / "episode.json", {**source, **overrides})
    publish_dataset(tmp_path, "earth")
    path = tmp_path / "lerobot"
    report = json.loads((path / "meta/verification.json").read_text())
    assert report["episodes"] == 1 and report["frames_verified"] == 89
    assert report["native_samples"] == 3 and report["format"] == "v3.0"
    assert not list(path.rglob("*.npz")) and not list(path.rglob("truth*"))
    (tmp_path / "train").rename(tmp_path / "archive")
    [(stored_key, meta, data)] = training_set(tmp_path, task, gravity="earth")
    assert stored_key == key and meta["frames_sha256"] == source["frames_sha256"]
    assert meta["camera"] == source["camera"] and meta["prompt"] == source["prompt"]
    for field in raw:
        np.testing.assert_array_equal(data[field], raw[field].astype(data[field].dtype))
    with pytest.raises(ValueError, match="expected zero gravity"):
        next(training_set(tmp_path, task, gravity="zero"))
    manifest = json.loads((path / MARKER).read_text())
    item = manifest["episodes"][0]
    item["values_sha256"] = "bad"
    write_json(path / MARKER, manifest)
    with pytest.raises(ValueError, match="corrupt training values"):
        next(training_set(tmp_path, task))
    item["meta"]["split"] = "test"
    write_json(path / MARKER, manifest)
    with pytest.raises(ValueError, match="unexpected expert episode"):
        next(training_set(tmp_path, task))
