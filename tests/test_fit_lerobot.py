"""Round-trip and corruption tests for the head-camera expert dataset."""

import hashlib
import json
import os
import shutil
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from assembly import fit_lerobot as lr


def _example(n, seed):
    rng = np.random.default_rng(seed)
    return {
        "rgb": rng.integers(0, 256, (n, 24, 32, 3), dtype=np.uint8),
        "state": rng.random((n, 14), dtype=np.float32),
        "action": rng.random((n, 14), dtype=np.float32),
        "timestamp": np.arange(n) / 25,
        "simulator_truth": rng.random((n, 7)),
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("rgb", np.zeros((4, 3, 24, 32), dtype=np.uint8), "RGB"),
        ("rgb", np.zeros((4, 24, 32, 3)), "RGB"),
        ("state", np.zeros((4, 13), dtype=np.float32), "state"),
        ("action", np.full((4, 14), np.nan, dtype=np.float32), "action"),
        ("action", np.zeros((4, 14), dtype=np.float64), "action"),
        ("timestamp", np.arange(4) / 24, "25 Hz"),
        ("timestamp", [0.0, 0.04, 0.04, 0.12], "25 Hz"),
        ("timestamp", np.arange(1, 5) / 25, "25 Hz"),
        ("seed", [2, 3], "seed"),
    ],
)
def test_invalid_inputs(tmp_path, key, value, message):
    file = tmp_path / "episode.npz"
    np.savez(file, **(_example(4, 42) | {key: value}))
    with pytest.raises(ValueError, match=message):
        lr._raw(file)


@pytest.mark.parametrize(("key", "idx"), [("state", 6), ("action", 13)])
def test_both_gripper_closures_are_normalized(tmp_path, key, idx):
    sample = _example(4, 55)
    sample[key][2, idx] = 1.03
    file = tmp_path / "sample.npz"
    np.savez(file, **sample)
    with pytest.raises(ValueError, match="gripper closure"):
        lr._raw(file)


def test_input_and_output_guards(tmp_path):
    with pytest.raises(ValueError, match="no input"):
        lr.build(tmp_path, tmp_path / "dataset")
    existing = tmp_path / "demo.npz"
    np.savez(existing, **_example(4, 6))
    with pytest.raises(FileExistsError):
        lr.build(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="consistent size"):
        lr._raw(existing, (48, 32))
    assert existing.is_file()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    python = os.environ.get(
        "LEROBOT_PYTHON", Path.home() / ".venvs/sat-lerobot/bin/python"
    )
    if not find_spec("lerobot") and not Path(python).is_file():
        pytest.skip(
            "install scripts/requirements-lerobot.txt in the writer environment"
        )
    folder = tmp_path_factory.mktemp("fit")
    raw, output = folder / "raw", folder / "dataset"
    raw.mkdir()
    np.savez_compressed(raw / "episode_0031.npz", **_example(13, 31))
    np.savez_compressed(raw / "episode_0002.npz", **_example(7, 17), seed=np.int64(17))
    report = lr.build(raw, output)
    return raw, output, report


def test_official_v3_lossless_head_camera_and_two_hands(dataset):
    raw, output, report = dataset
    assert lr.verify(output) == report
    assert report["format"] == "v3.0" and report["fps"] == 25
    assert report["episodes"] == 2 and report["frames_verified"] == 20
    assert report["native_samples"] == 6
    info = json.loads((output / "meta/info.json").read_text())
    assert info["splits"] == {"train": "0:2"}
    assert set(info["features"]) == {
        "observation.images.head",
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    assert info["features"][lr.RGB]["shape"] == [3, 24, 32]
    assert info["features"][lr.STATE]["names"][6::7] == [
        "arm1_gripper_closure",
        "arm2_gripper_closure",
    ]
    assert info["features"][lr.ACTION]["names"][6::7] == [
        "arm1_gripper_command",
        "arm2_gripper_command",
    ]
    assert info["video_path"] is None
    assert not list(output.rglob("*.npz"))
    for first in (True, False):
        episodes = list(lr.read_episodes(output, first_rgb_only=first))
        assert [ep["seed"] for ep in episodes] == [17, 31]
        for i, ep in enumerate(episodes):
            assert ep["episode_index"] == i and ep["split"] == "train"
            source = raw / ep["source"]
            assert (
                hashlib.sha256(source.read_bytes()).hexdigest() == ep["source_sha256"]
            )
            with np.load(source, allow_pickle=False) as arrays:
                expected = arrays["rgb"][:1] if first else arrays["rgb"]
                np.testing.assert_array_equal(ep["rgb"], expected)
                for k in ("state", "action", "timestamp"):
                    np.testing.assert_array_equal(ep[k], arrays[k].astype(np.float32))


@pytest.mark.parametrize("field", [lr.RGB, lr.ACTION, lr.STATE, "timestamp", "index"])
def test_first_frame_training_reader_checks_its_inputs(dataset, tmp_path, field):
    root = shutil.copytree(dataset[1], tmp_path / "bad")
    path = next((root / "data").rglob("*.parquet"))
    table = pq.read_table(path)
    spec = table.schema.field(field)
    values = table[field].to_pylist()
    if field == lr.RGB:
        values[0] = values[1]
    elif field in (lr.STATE, lr.ACTION):
        values[5][9] += 0.05
    else:
        values[6] = values[5]
    bad = table.set_column(
        table.schema.get_field_index(field), spec, pa.array(values, type=spec.type)
    )
    pq.write_table(bad, path)
    with pytest.raises(ValueError, match="training values|frame indices"):
        list(lr.read_episodes(root, first_rgb_only=True))


@pytest.mark.parametrize(
    ("field", "value"), [("split", "test"), ("seed", 567), ("length", 4)]
)
def test_source_identity_and_split_are_bound_to_the_frames(
    dataset, tmp_path, field, value
):
    root = shutil.copytree(dataset[1], tmp_path / "bad")
    path = root / lr.MANIFEST
    metadata = json.loads(path.read_text())
    metadata["episodes"][0][field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="episode boundaries|training values"):
        list(lr.read_episodes(root, first_rgb_only=True))


def test_full_reader_checks_images_after_the_first_observation(dataset, tmp_path):
    root = shutil.copytree(dataset[1], tmp_path / "bad")
    path = next((root / "data").rglob("*.parquet"))
    table = pq.read_table(path)
    spec = table.schema.field(lr.RGB)
    values = table[lr.RGB].to_pylist()
    values[-1] = values[-2]
    pq.write_table(
        table.set_column(
            table.schema.get_field_index(lr.RGB), spec, pa.array(values, type=spec.type)
        ),
        path,
    )
    with pytest.raises(ValueError, match="training values in episode 1"):
        list(lr.read_episodes(root))
