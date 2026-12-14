"""Local LeRobot v3 expert dataset. Only the writer needs the separate LeRobot environment."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .episodes import recordings, validate, write_json
from .scene import DT, HEIGHT, ROOT, TASKS, WIDTH

FPS = round(1 / DT)
JOINTS = [f"joint_{i}" for i in range(1, 7)]
XYZ = list("xyz")
RGB = "observation.images.overhead"
DEPTH = "observation.depth"
VECTORS = {
    "state": ("observation.state", JOINTS + ["gripper_closure"]),
    "action": ("action", JOINTS + ["gripper_command"]),
    "velocity": ("observation.velocity", JOINTS),
    "tcp": ("observation.tcp", XYZ),
    "rotation": ("observation.rotation", [f"r{i}{j}" for i in range(3) for j in range(3)]),
    "target_tcp": ("target_tcp", XYZ),
}
FEATURES = {
    RGB: {"dtype": "image", "shape": (3, HEIGHT, WIDTH), "names": ["channel", "height", "width"]},
    DEPTH: {"dtype": "float32", "shape": (HEIGHT, WIDTH), "names": ["height", "width"]},
    "phase": {"dtype": "string", "shape": (1,), "names": None},
    **{
        col: {"dtype": "float32", "shape": (len(names),), "names": names}
        for col, names in VECTORS.values()
    },
}
MARKER = "meta/assembly.json"
FORMAT = "a0912_2f85_expert_v1"


def _signature(arrays):
    """Hash the training values in their stored precision, independent of parquet chunking."""
    h = hashlib.sha256()
    for key in ("rgb", "depth", *VECTORS):
        a = np.ascontiguousarray(arrays[key], dtype="u1" if key == "rgb" else "<f4")
        h.update(memoryview(a).cast("B"))
    h.update(json.dumps(arrays["phase"].tolist(), ensure_ascii=False).encode())
    return h.hexdigest()


def _manifest(path):
    meta = json.loads((path / MARKER).read_text(encoding="utf8"))
    if meta["format"] != FORMAT:
        raise ValueError(f"unknown dataset at {path}")
    return meta


def _decode(table, meta):
    n = meta["steps"]
    if len(table) != n or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError("incomplete or unordered LeRobot episode")
    t = np.arange(n) * DT
    if not np.allclose(table["timestamp"].to_numpy(), t, atol=1e-6, rtol=0):
        raise ValueError("unexpected frame timestamps")
    depth = table[DEPTH].combine_chunks()
    # Hugging Face registers an Array2D extension when imported in the writer process.
    depth = getattr(depth, "storage", depth)
    frames = [
        np.asarray(Image.open(io.BytesIO(v["bytes"])).convert("RGB")) for v in table[RGB].to_pylist()
    ]
    arrays = {
        "time": t,
        "rgb": np.stack(frames),
        "depth": depth.values.values.to_numpy().reshape(n, HEIGHT, WIDTH),
        "phase": np.asarray(table["phase"].to_pylist()),
        **{
            key: np.asarray(table[col].to_pylist(), dtype=np.float32)
            for key, (col, _) in VECTORS.items()
        },
    }
    arrays["rotation"] = arrays["rotation"].reshape(n, 3, 3)
    validate(arrays, meta)
    return arrays


def read_episodes(path, task=None, gravity=None):
    """Read a bounded episode at a time, without importing PyTorch or the LeRobot training stack."""
    import pyarrow.parquet as pq

    manifest = _manifest(path)
    info = json.loads((path / "meta/info.json").read_text())
    entries = manifest["episodes"]
    if (info["codebase_version"], info["fps"], info["total_episodes"]) != ("v3.0", FPS, len(entries)):
        raise ValueError("invalid LeRobot dataset version, rate or episode count")
    if gravity is not None and manifest["gravity"] != gravity:
        raise ValueError(f"expected {gravity} gravity in {path}")
    tasks = {r["task_index"]: r["task"] for r in pq.read_table(path / "meta/tasks.parquet").to_pylist()}
    columns = ["episode_index", "data/chunk_index", "data/file_index", "length", "dataset_from_index"]
    index = pq.read_table(path / "meta/episodes", columns=columns).to_pylist()
    if sorted(r["episode_index"] for r in index) != list(range(len(entries))):
        raise ValueError("inconsistent LeRobot episode index")
    offset = 0
    for row in sorted(index, key=lambda r: r["episode_index"]):
        i = row["episode_index"]
        item = entries[i]
        meta = item["meta"]
        if (meta["split"], meta["source"], meta.get("gravity", "earth"), meta["outcome"]["success"]) != (
            "train",
            "expert",
            manifest["gravity"],
            True,
        ) or meta["task"] not in TASKS:
            raise ValueError(f"unexpected expert episode {i}")
        if row["dataset_from_index"] != offset or row["length"] != meta["steps"]:
            raise ValueError(f"invalid LeRobot boundaries for episode {i}")
        offset += row["length"]
        if task is not None and task != meta["task"]:
            continue
        file = path / info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        table = pq.read_table(file, filters=[("episode_index", "=", i)], use_threads=False)
        if not np.array_equal(
            table["index"].to_numpy(), row["dataset_from_index"] + np.arange(meta["steps"])
        ) or any(tasks[k] != meta["prompt"] for k in table["task_index"].to_pylist()):
            raise ValueError(f"bad LeRobot indices or task for episode {i}")
        arrays = _decode(table, meta)
        if _signature(arrays) != item["values_sha256"]:
            raise ValueError(f"corrupt training values in episode {i}")
        yield item["key"], {**meta, "lerobot_sha256": item["values_sha256"]}, arrays
    if offset != info["total_frames"]:
        raise ValueError("invalid total frame count")


def _write(path, root, gravity, repo_id):
    from datasets import disable_progress_bars
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    disable_progress_bars()
    dataset = LeRobotDataset.create(
        repo_id,
        root=path,
        fps=FPS,
        features=FEATURES,
        robot_type="a0912_2f85",
        use_videos=False,
        video_backend="pyav",
    )
    entries = []
    try:
        for task in TASKS:
            for key, meta, a in recordings(root, task, "expert", gravity):
                for i in range(meta["steps"]):
                    dataset.add_frame(
                        {
                            RGB: a["rgb"][i],
                            DEPTH: a["depth"][i],
                            "phase": str(a["phase"][i]),
                            "task": meta["prompt"],
                            **{
                                col: a[k][i].astype(np.float32).reshape(-1)
                                for k, (col, _) in VECTORS.items()
                            },
                        }
                    )
                dataset.save_episode()
                # No scorer traces, privileged positions from the simulator or human records in the features.
                meta["outcome"] = {"success": True}
                entries.append({"key": key, "meta": meta, "values_sha256": _signature(a)})
            print(f"{task}: {len(entries)} episodes so far", flush=True)
    finally:
        dataset.finalize()
    if not entries:
        raise ValueError(f"no successful expert demonstrations under {root}/train")
    write_json(
        path / MARKER, {"format": FORMAT, "gravity": gravity, "repo_id": repo_id, "episodes": entries}
    )


def verify(path):
    """Check every value via parquet and boundary samples via the native LeRobot API."""
    from importlib.metadata import version

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    manifest = _manifest(path)
    dataset = LeRobotDataset(manifest["repo_id"], root=path, video_backend="pyav")
    count = samples = 0
    tasks = Counter()
    models = Counter()
    for i, (_, meta, a) in enumerate(read_episodes(path)):
        tasks[meta["task"]] += 1
        models[meta["model_sha256"]] += 1
        for j in (0, meta["steps"] // 2, meta["steps"] - 1):
            row = dataset[count + j]
            if (
                row["task"] != meta["prompt"]
                or int(row["episode_index"]) != i
                or int(row["frame_index"]) != j
            ):
                raise ValueError(f"LeRobot identity mismatch {i}/{j}")
            pixels = row[RGB].numpy().transpose(1, 2, 0)
            if pixels.dtype != np.uint8:
                pixels = np.rint(pixels * 255).astype(np.uint8)
            np.testing.assert_array_equal(pixels, a["rgb"][j])
            np.testing.assert_array_equal(row[DEPTH].numpy(), a["depth"][j])
            for k, (col, _) in VECTORS.items():
                np.testing.assert_array_equal(row[col].numpy(), a[k][j].reshape(-1))
            samples += 1
        count += meta["steps"]
    if len(dataset) != count or count == 0:
        raise ValueError("bad frame count")
    return {
        "lerobot": version("lerobot"),
        "format": "v3.0",
        "gravity": manifest["gravity"],
        "episodes": sum(tasks.values()),
        "frames_verified": count,
        "native_samples": samples,
        "fps": FPS,
        "tasks": tasks,
        "source_model_sha256": models,
    }


def _identities(manifest):
    return {(x["meta"]["task"], x["key"], x["meta"]["frames_sha256"]) for x in manifest["episodes"]}


def build_dataset(root, gravity):
    """Stage, verify and swap the entire expert set, retaining the old copy on failure."""
    dest = root / "lerobot"
    if dest.is_symlink():
        raise ValueError("refusing to replace a linked dataset")
    current = _manifest(dest) if dest.exists() else None
    if current and current["gravity"] != gravity:
        raise ValueError("refusing to replace a different gravity dataset")
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryDirectory(dir=root) as staging:
        local = Path(scratch) / "lerobot"
        _write(local, root, gravity, f"local/a0912_{gravity}")
        if current and not _identities(current).issubset(_identities(_manifest(local))):
            raise ValueError("missing or modified previous recordings, refusing to replace the dataset")
        staged = Path(staging) / "lerobot"
        shutil.copytree(local, staged)
        report = verify(staged)
        write_json(staged / "meta/verification.json", report)
        previous = Path(staging) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            staged.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    print(dest, json.dumps(report, ensure_ascii=False), flush=True)


def publish_dataset(root, gravity, verify_only=False):
    from importlib.util import find_spec

    default = sys.executable if find_spec("lerobot") else Path.home() / ".venvs/sat-lerobot/bin/python"
    python = os.environ.get("LEROBOT_PYTHON", str(default))
    if not Path(python).is_file():
        raise FileNotFoundError(
            "Install scripts/requirements-lerobot.txt and set LEROBOT_PYTHON. Raw recordings retained."
        )
    subprocess.run(
        [
            python,
            "-m",
            "assembly.lerobot_data",
            str(root.resolve()),
            gravity,
            "verify" if verify_only else "build",
        ],
        cwd=ROOT,
        check=True,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        },
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if sys.argv[3:] == ["verify"]:
        folder = directory / "lerobot"
        if _manifest(folder)["gravity"] != sys.argv[2]:
            raise ValueError("unexpected gravity")
        print(json.dumps(verify(folder), ensure_ascii=False))
    else:
        build_dataset(directory, sys.argv[2])
